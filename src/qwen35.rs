//! Conversión directa de la familia Qwen3.5 densa (0.8B, 2B, 4B, 9B, 27B) de safetensors a HNFv10.
//!
//! La familia alterna dos tipos de capa: tres de cada cuatro son Gated DeltaNet (atención lineal
//! con un estado recurrente en lugar de caché) y la cuarta es atención con puerta de salida. La
//! MLP es la SwiGLU de siempre. El estudio está en Hector-engine,
//! `informes/estudio-qwen3.6-35b-2026-11-16`.
//!
//! Nombres canónicos. Lo que el motor ya conoce se llama como en Qwen3 (`attn.q_proj`,
//! `ln_attn_in`, `mlp.gate`…). Lo nuevo va bajo `lin.`:
//!
//! | checkpoint (`linear_attn.`) | canónico | |
//! |---|---|---|
//! | `in_proj_qkv.weight` | `lin.qkv.weight` | consulta, clave y valor, antes de la convolución |
//! | `in_proj_z.weight` | `lin.z.weight` | la puerta de la norma de salida |
//! | `in_proj_a.weight`, `in_proj_b.weight` | `lin.a.weight`, `lin.b.weight` | olvido y escritura, una fila por cabeza |
//! | `conv1d.weight` `[C, 1, K]` | `lin.conv.weight` `[C, K]` | convolución causal canal a canal |
//! | `A_log`, `dt_bias` | `lin.a_log`, `lin.dt_bias` | |
//! | `norm.weight` | `lin.norm.weight` | norma por cabeza de valor |
//! | `out_proj.weight` | `lin.out.weight` | |
//!
//! **Las normas de la familia van centradas en cero**: la referencia multiplica por `1 + peso`.
//! Aquí se guarda ya `1 + peso` en las normas de capa, la final y las de consulta y clave, para
//! que el motor las aplique como cualquier otra RMSNorm. La norma `lin.norm` no: esa usa el peso
//! tal cual. Convertir sin esto da un modelo que arranca y no dice nada con sentido.
//!
//! En las capas de atención `q_proj` tiene el doble de filas: por cabeza, la primera mitad es
//! la consulta y la segunda una puerta. Se guarda entera y el motor la parte.
//!
//! Los datos propios de la familia viajan como propiedades de la configuración (`layer_types`,
//! `linear_*`, `attn_output_gate`): la configuración binaria no los tiene y no se toca.
//!
//! Por defecto todo va en FP16, tal como viene: es lo que hace falta para comparar el motor con
//! la referencia sin el ruido de la cuantización. Con `Levels` se elige el escalón de cada grupo
//! de matrices por separado (embedding, cabeza, atención, capa lineal, MLP y expertos), para
//! poder medir qué aguanta cada uno. Normas, vectores, la convolución, las puertas `lin.a` y
//! `lin.b`, el enrutador y la puerta del experto compartido se quedan siempre en FP16. Se dejan
//! fuera la torre visual (`model.visual.*`, salvo con `vision`) y el módulo de predicción
//! múltiple (`mtp.*`, salvo con `mtp` en el Qwen4: ver `map_mtp`).
//!
//! **Qwen4 MoE** (`model_type: qwen4_moe`) es esta familia con dos piezas más, y va por aquí:
//!
//! | checkpoint | canónico | |
//! |---|---|---|
//! | `layers.N.attn_hyper_connection.*`, `mlp_hyper_connection.*` | `layerN.hc_attn.*`, `hc_mlp.*` | `norm` (1 + peso), `down`, `up`, `inject` |
//! | `hyper_connection_mixer.*` | `hc_out.*` | el último mezclador; no hay norma final |
//! | `layers.N.ple.*_proj`, `norm_*`, `conv1d` | `layerN.ple.key`, `value`, `norm_*`, `conv` | la PLE de n-gramas |
//! | `ple.ple_embedding.ngram_embedding.shard_K` | `layerN.ple.ngram_table.weight` | los trozos juntados por filas |
//! | `self_attn.indexer.*` | `attn.indexer.qk`, `q_norm`, `k_norm` | el indexador QSA |
//!
//! Desaparecen las normas de capa y la final. La tabla de n-gramas (unos 160 millones de filas
//! de 128 en el 35B) va en su propio escalón, `ple=`, por bloques de 32. Los enteros de 64 bits del
//! hash (multiplicadores, tamaños y desplazamientos de las cabezas) van como propiedades
//! (`ple_layer_multipliers`…), igual que `hc_count`, `ple_*`, `indexer_*` y
//! `linear_output_gate`. Todo lo demás nuevo se queda en FP16.
use crate::file::{open, verify_tensors, Builder};
use crate::format::align_up;
use crate::hints::binary::build_execution_hints_binary;
use crate::metadata::{kind, step, Component, Metadata, Property, Step, Tensor, Value};
use crate::SafetensorReader;
use anyhow::{bail, ensure, Context, Result};
use half::{bf16, f16};
use rayon::prelude::*;
use serde_json::json;
use std::io::Write;
use std::path::Path;

pub struct Options<'a> {
    pub model: &'a Path,
    pub out: &'a Path,
    pub commit: &'a str,
    pub levels: Levels,
    /// Añade la torre visual como componente opcional, en FP16 y sin cuantizar.
    pub vision: bool,
    /// Qwen4: guarda la capa MTP con nombres `mtp.*` (ver `map_mtp`); si no, se deja fuera.
    pub mtp: bool,
    /// Importancia por columna para lo que vaya en HQ44 o HQ52 (`scripts/importancia.py`): un
    /// `<dir>/<nombre del peso en el checkpoint>.f32` por matriz, un f32 por columna de
    /// entrada. Con ella, cada una de esas matrices tiene que traer la suya; sin ella, HQ44 va
    /// con importancia 1 y HQ52 con el paso del máximo de cada grupo, como siempre.
    /// Los expertos empaquetados de un MoE la llevan por experto: `[expertos, columnas]` en el
    /// mismo fichero. El embedding (una tabla) va siempre sin ella.
    pub importance: Option<&'a Path>,
    /// Capas con el `down` de los expertos en HQ52 en vez de HQ44 (pide `experts=hq44`).
    pub experts_down_hq52: &'a [usize],
}

/// La importancia de una matriz que va en HQ44 o HQ52, o vacía si no se calibra.
fn importance_for(dir: Option<&Path>, t: &Planned) -> Result<Vec<f32>> {
    let Some(dir) = dir else { return Ok(Vec::new()) };
    // El embedding es una tabla: se leen sus filas enteras, no se multiplica por una entrada.
    let calibrated = t.dtype == crate::hqs::v4::DTYPE || t.dtype == "hq52" || t.dtype == crate::hqs::g16::DTYPE;
    // Los expertos, [expertos, filas, columnas]: una importancia por experto, seguidas.
    let experts = t.shape.len() == 3 && t.canonical.contains(".moe.experts.");
    if !calibrated || !(t.shape.len() == 2 || experts) || t.canonical.ends_with("token_embedding.weight") {
        return Ok(Vec::new());
    }
    let cols = if experts { t.shape[0] * t.shape[2] } else { t.shape[1] };
    let path = dir.join(format!("{}.f32", t.source));
    // La importancia sale de pasar el modelo, que no pasa por el MTP: sin la suya, va sin calibrar.
    if t.canonical.starts_with("text.mtp.") && !path.exists() { return Ok(Vec::new()); }
    let bytes = std::fs::read(&path).with_context(|| format!("falta la importancia {}", path.display()))?;
    ensure!(bytes.len() == cols * 4, "{}: la importancia trae {} bytes y se esperan {}", t.source, bytes.len(), cols * 4);
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// El escalón de cada grupo de matrices. Los nombres son los dtype del HNF.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Levels {
    pub emb: &'static str, pub head: &'static str, pub attn: &'static str,
    pub lin: &'static str, pub mlp: &'static str, pub experts: &'static str,
    /// `mlp.down` aparte del resto de la MLP (grupo `mlp_down`); `None`: el de la MLP.
    pub mlp_down: Option<&'static str>,
    /// La tabla de n-gramas del Qwen4: fp16, o por bloques de 32 (q8 o iq4nl).
    pub ple: &'static str,
}

impl Levels {
    pub fn fp16() -> Self {
        Levels { emb: "fp16", head: "fp16", attn: "fp16", lin: "fp16", mlp: "fp16", experts: "fp16", mlp_down: None, ple: "fp16" }
    }

    /// `grupo=escalón` separados por comas, sobre una base en FP16. Grupos: `emb`, `head`,
    /// `attn`, `lin`, `mlp`, `mlp_down` (solo `mlp.down`, pisa a `mlp`), `experts`, `ple` y `todo`.
    /// Escalones: `fp16`, `hq8`, `hq52`, `hq44` y `hq31_g16` (3 bits, para tarjetas de 6 GB). Los expertos admiten `fp16`, `hq44` o `hq31_g16`, que es lo que lee el MoE del motor
    /// (`hq31_g16` desde el 2026-12-12).
    /// La tabla de n-gramas (`ple`, Qwen4) va aparte: `fp16`, `q8` o `iq4nl`, por bloques de
    /// 32 para que cada fila se lea sola; `todo` no la toca.
    pub fn parse(spec: &str) -> Result<Self> {
        let mut levels = Levels::fp16();
        for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (group, level) = part.split_once('=').with_context(|| format!("«{part}»: se espera grupo=escalón"))?;
            if group == "ple" {
                levels.ple = match level {
                    "fp16" => "fp16", "q8" | "q8_b32" => crate::hqs::b32::Q8_B32,
                    "iq4nl" | "iq4nl_b32" => crate::hqs::b32::IQ4NL_B32,
                    other => bail!("la tabla de n-gramas va en fp16, q8 o iq4nl, no en {other}"),
                };
                continue;
            }
            let level = match level {
                "fp16" => "fp16", "hq8" | "hq8k" => "hq8", "hq52" | "hq52k" => "hq52",
                "hq44" | "hq44k" => crate::hqs::v4::DTYPE,
                "hq31_g16" => crate::hqs::g16::DTYPE,
                other => bail!("escalón desconocido: {other} (fp16, hq8, hq52, hq44 o hq31_g16)"),
            };
            match group {
                "emb" => levels.emb = level, "head" => levels.head = level, "attn" => levels.attn = level,
                "lin" => levels.lin = level, "mlp" => levels.mlp = level, "experts" => levels.experts = level,
                "mlp_down" => levels.mlp_down = Some(level),
                "todo" => {
                    levels = Levels { emb: level, head: level, attn: level, lin: level, mlp: level, ..levels };
                }
                other => bail!("grupo desconocido: {other} (emb, head, attn, lin, mlp, mlp_down, experts, ple o todo)"),
            }
        }
        ensure!(levels.experts == "fp16" || levels.experts == crate::hqs::v4::DTYPE || levels.experts == crate::hqs::g16::DTYPE,
            "los expertos van en fp16, hq44 o hq31_g16: el MoE del motor no lee otro escalón");
        Ok(levels)
    }

    pub fn describe(&self) -> String {
        let down = self.mlp_down.map(|d| format!(",mlp_down={d}")).unwrap_or_default();
        format!("emb={},head={},attn={},lin={},mlp={}{down},experts={},ple={}", self.emb, self.head, self.attn, self.lin, self.mlp,
            self.experts, self.ple)
    }

    /// El escalón de un tensor por su nombre canónico (sin el prefijo `text.`).
    pub(crate) fn of(&self, canonical: &str, shape: &[usize]) -> Result<&'static str> {
        let part = canonical.rsplit_once('.').map_or(canonical, |(head, _)| head);
        let part = part.split_once('.').filter(|(first, _)| first.starts_with("layer") || *first == "mtp").map_or(part, |(_, rest)| rest);
        let level = match part {
            "token_embedding" => self.emb,
            "lm_head" => self.head,
            "attn.q_proj" | "attn.k_proj" | "attn.v_proj" | "attn.o_proj" => self.attn,
            "lin.qkv" | "lin.z" | "lin.out" => self.lin,
            "mlp.down" => self.mlp_down.unwrap_or(self.mlp),
            "mlp.gate" | "mlp.up" => self.mlp,
            "moe.experts.gate_up" | "moe.experts.down" => self.experts,
            "ple.ngram_table" => {
                ensure!(self.ple == "fp16" || (shape.len() == 2 && shape[1] % crate::hqs::b32::BLOCK == 0),
                    "{canonical}: {} pide filas de un múltiplo de 32 y tiene {:?}", self.ple, shape);
                return Ok(self.ple);
            }
            _ => "fp16",
        };
        ensure!(level == "fp16" || (shape.len() >= 2 && shape.last().map_or(false, |&c| c % 256 == 0)),
            "{canonical}: {level} pide filas de un múltiplo de 256 columnas y tiene {:?}", shape);
        Ok(level)
    }
}

pub(crate) fn stored_bytes(dtype: &str, elements: u64) -> u64 {
    match dtype {
        "hq8" => crate::hqs::hq8_size(elements as usize) as u64,
        "hq52" => crate::hqs::hq52_size(elements as usize) as u64,
        "hq44" => elements / 256 * 152,
        "hq31_g16" => crate::hqs::g16::size(elements as usize) as u64,
        "q8_b32" | "iq4nl_b32" => crate::hqs::b32::size(dtype, elements as usize).unwrap() as u64,
        _ => elements * 2,
    }
}

/// Filas por tanda al cuantizar: acota la RAM con el embedding y con los expertos.
const ROWS_PER_BATCH: usize = 8192;

pub(crate) const TENSOR_ALIGN: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Change { None, PlusOne }

#[derive(Debug, PartialEq)]
pub struct Mapped { pub canonical: String, pub layer: i32, pub plus_one: bool }

/// Nombre canónico de un tensor del checkpoint, o `None` si no es del modelo de texto.
pub fn map_tensor(name: &str) -> Option<Mapped> {
    let global = |canonical: &str, plus_one| Some(Mapped { canonical: canonical.into(), layer: -1, plus_one });
    // La cabeza propia, en los modelos que no la comparten con el embedding.
    if name == "lm_head.weight" { return global("lm_head.weight", false); }
    let rest = name.strip_prefix("model.language_model.")?;
    match rest {
        "embed_tokens.weight" => return global("token_embedding.weight", false),
        "norm.weight" => return global("final_norm.weight", true),
        // Qwen4: el último mezclador de las hyper-connections hace de norma final.
        "hyper_connection_mixer.hc_norm.weight" => return global("hc_out.norm.weight", true),
        "hyper_connection_mixer.input_mix_weight_down.weight" => return global("hc_out.down.weight", false),
        "hyper_connection_mixer.input_mix_weight_up.weight" => return global("hc_out.up.weight", false),
        _ => {}
    }
    let rest = rest.strip_prefix("layers.")?;
    let (index, part) = rest.split_once('.')?;
    let layer: i32 = index.parse().ok()?;
    let (canonical, plus_one) = match part {
        "input_layernorm.weight" => ("ln_attn_in.weight", true),
        "post_attention_layernorm.weight" => ("ln_attn_out.weight", true),
        "mlp.gate_proj.weight" => ("mlp.gate.weight", false),
        "mlp.up_proj.weight" => ("mlp.up.weight", false),
        "mlp.down_proj.weight" => ("mlp.down.weight", false),
        // MoE. El experto compartido es una MLP densa y ocupa los nombres de la MLP; ojo,
        // que en el checkpoint `mlp.gate` es el enrutador y no la puerta de una MLP.
        "mlp.gate.weight" => ("moe.router.weight", false),
        "mlp.experts.gate_up_proj" => ("moe.experts.gate_up.weight", false),
        "mlp.experts.down_proj" => ("moe.experts.down.weight", false),
        "mlp.shared_expert.gate_proj.weight" => ("mlp.gate.weight", false),
        "mlp.shared_expert.up_proj.weight" => ("mlp.up.weight", false),
        "mlp.shared_expert.down_proj.weight" => ("mlp.down.weight", false),
        "mlp.shared_expert_gate.weight" => ("moe.shared_gate.weight", false),
        "self_attn.q_proj.weight" => ("attn.q_proj.weight", false),
        "self_attn.k_proj.weight" => ("attn.k_proj.weight", false),
        "self_attn.v_proj.weight" => ("attn.v_proj.weight", false),
        "self_attn.o_proj.weight" => ("attn.o_proj.weight", false),
        "self_attn.q_norm.weight" => ("attn.q_norm.weight", true),
        "self_attn.k_norm.weight" => ("attn.k_norm.weight", true),
        "linear_attn.in_proj_qkv.weight" => ("lin.qkv.weight", false),
        "linear_attn.in_proj_z.weight" => ("lin.z.weight", false),
        "linear_attn.in_proj_a.weight" => ("lin.a.weight", false),
        "linear_attn.in_proj_b.weight" => ("lin.b.weight", false),
        "linear_attn.conv1d.weight" => ("lin.conv.weight", false),
        "linear_attn.A_log" => ("lin.a_log", false),
        "linear_attn.dt_bias" => ("lin.dt_bias", false),
        "linear_attn.norm.weight" => ("lin.norm.weight", false),
        "linear_attn.out_proj.weight" => ("lin.out.weight", false),
        // Qwen4. Hyper-connections: un mezclador antes de cada bloque (atención o DeltaNet, y MoE).
        "attn_hyper_connection.hc_norm.weight" => ("hc_attn.norm.weight", true),
        "attn_hyper_connection.input_mix_weight_down.weight" => ("hc_attn.down.weight", false),
        "attn_hyper_connection.input_mix_weight_up.weight" => ("hc_attn.up.weight", false),
        "attn_hyper_connection.block_inject_weight.weight" => ("hc_attn.inject.weight", false),
        "mlp_hyper_connection.hc_norm.weight" => ("hc_mlp.norm.weight", true),
        "mlp_hyper_connection.input_mix_weight_down.weight" => ("hc_mlp.down.weight", false),
        "mlp_hyper_connection.input_mix_weight_up.weight" => ("hc_mlp.up.weight", false),
        "mlp_hyper_connection.block_inject_weight.weight" => ("hc_mlp.inject.weight", false),
        // La PLE de n-gramas. La tabla viene en trozos y se junta en `ple_table` (ver convert).
        "ple.key_proj.weight" => ("ple.key.weight", false),
        "ple.value_proj.weight" => ("ple.value.weight", false),
        "ple.norm_key.weight" => ("ple.norm_key.weight", true),
        "ple.norm_query.weight" => ("ple.norm_query.weight", true),
        "ple.norm_conv.weight" => ("ple.norm_conv.weight", true),
        "ple.conv1d.weight" => ("ple.conv.weight", false),
        // El indexador QSA de las capas de atención.
        "self_attn.indexer.index_qk_proj.weight" => ("attn.indexer.qk.weight", false),
        "self_attn.indexer.q_layernorm.weight" => ("attn.indexer.q_norm.weight", true),
        "self_attn.indexer.k_layernorm.weight" => ("attn.indexer.k_norm.weight", true),
        _ => return None,
    };
    Some(Mapped { canonical: format!("layer{layer}.{canonical}"), layer, plus_one })
}

/// Nombre canónico de un tensor de la torre visual (`model.visual.*`), con su capa.
///
/// | checkpoint | canónico | |
/// |---|---|---|
/// | `patch_embed.proj` `[W, 3, 2, 16, 16]` | `vision.patch_embed` `[W, 1536]` | la convolución 3D, como lineal |
/// | `pos_embed.weight` | `vision.pos_embed.weight` | rejilla aprendida de 48×48 |
/// | `blocks.N.norm1`, `norm2` | `vision.layerN.ln1`, `ln2` | con sesgo |
/// | `blocks.N.attn.qkv`, `attn.proj` | `vision.layerN.attn.qkv`, `attn.proj` | con sesgo |
/// | `blocks.N.mlp.linear_fc1`, `linear_fc2` | `vision.layerN.mlp.fc1`, `fc2` | |
/// | `merger.norm`, `linear_fc1`, `linear_fc2` | `vision.merger.norm`, `fc1`, `fc2` | la fusión 2×2 |
pub fn map_vision(name: &str) -> Option<(String, i32)> {
    let rest = name.strip_prefix("model.visual.")?;
    let (rest, kind) = rest.rsplit_once('.')?;
    if kind != "weight" && kind != "bias" { return None; }
    let (canonical, layer) = match rest {
        "patch_embed.proj" => ("patch_embed".to_string(), -1),
        "pos_embed" if kind == "weight" => ("pos_embed".to_string(), -1),
        "merger.norm" => ("merger.norm".to_string(), -1),
        "merger.linear_fc1" => ("merger.fc1".to_string(), -1),
        "merger.linear_fc2" => ("merger.fc2".to_string(), -1),
        _ => {
            let (index, part) = rest.strip_prefix("blocks.")?.split_once('.')?;
            let layer: i32 = index.parse().ok()?;
            let part = match part {
                "norm1" => "ln1", "norm2" => "ln2", "attn.qkv" => "attn.qkv", "attn.proj" => "attn.proj",
                "mlp.linear_fc1" => "mlp.fc1", "mlp.linear_fc2" => "mlp.fc2",
                _ => return None,
            };
            (format!("layer{layer}.{part}"), layer)
        }
    };
    Some((format!("vision.{canonical}.{kind}"), layer))
}

/// Tensores que se dejan fuera a propósito. Cualquier otro sin nombre canónico es un error:
/// mejor parar que convertir un modelo al que le falta una pieza.
fn skipped(name: &str) -> bool {
    name.starts_with("model.visual.") || name.starts_with("mtp.")
}

/// Nombre canónico de un tensor de la capa MTP del Qwen4 (`mtp.*`), la que propone el token
/// siguiente al siguiente para la decodificación especulativa. Va con nombres `mtp.<pieza>` y
/// no `layerN.`: para el motor no es una capa más del modelo, sino lo que se pasa después.
///
/// | checkpoint | canónico | |
/// |---|---|---|
/// | `fc_hidden`, `fc_embedding` | `mtp.fc_hidden`, `mtp.fc_embedding` | 2048×2048; la primera, a cada corriente |
/// | `pre_fc_norm_hidden`, `pre_fc_norm_embedding` | `mtp.norm_hidden`, `mtp.norm_embedding` | 1 + peso; la primera sobre las 4 corrientes a la vez |
/// | `layers.0.*` | `mtp.<lo de una capa de atención>` | `mtp.attn.*`, `mtp.moe.*`, `mtp.hc_attn.*`… |
/// | `hyper_connection_mixer.*` | `mtp.hc_out.*` | su último mezclador, sin inject |
pub fn map_mtp(name: &str) -> Option<Mapped> {
    let rest = name.strip_prefix("mtp.")?;
    let mtp = |canonical: &str, plus_one| Some(Mapped { canonical: format!("mtp.{canonical}"), layer: -1, plus_one });
    match rest {
        "fc_hidden.weight" => return mtp("fc_hidden.weight", false),
        "fc_embedding.weight" => return mtp("fc_embedding.weight", false),
        "pre_fc_norm_hidden.weight" => return mtp("norm_hidden.weight", true),
        "pre_fc_norm_embedding.weight" => return mtp("norm_embedding.weight", true),
        "hyper_connection_mixer.hc_norm.weight" => return mtp("hc_out.norm.weight", true),
        "hyper_connection_mixer.input_mix_weight_down.weight" => return mtp("hc_out.down.weight", false),
        "hyper_connection_mixer.input_mix_weight_up.weight" => return mtp("hc_out.up.weight", false),
        _ => {}
    }
    let part = rest.strip_prefix("layers.0.")?;
    let layer = map_tensor(&format!("model.language_model.layers.0.{part}"))?;
    let canonical = layer.canonical.strip_prefix("layer0.")?;
    mtp(canonical, layer.plus_one)
}

/// Tensores del MTP del Qwen4 con `--mtp`: los de una capa de atención con MoE e
/// hyper-connections, sus dos proyecciones, sus dos normas y su último mezclador.
pub const MTP_TENSORS: usize = 31;

/// Las marcas del chat (ChatML) para el formato propio del motor, el que usa cuando no recibe
/// la conversación ya formateada con la plantilla Jinja. Son las que escribe esa plantilla:
///
/// | propiedad | Qwen3.5/3.6 | Qwen4 |
/// |---|---|---|
/// | `chat_turn_open`, `chat_turn_close` | `<\|im_start\|>`, `<\|im_end\|>` | igual |
/// | `chat_think_open`, `chat_think_close` | `<think>`, `</think>` | igual |
/// | `chat_assistant_role` | `assistant` | igual |
/// | `chat_assistant_thinking` | `<think>\n` | `<think>` |
/// | `chat_assistant_no_thinking` | `<think>\n\n</think>\n\n` | `<think></think>` |
/// | `chat_system_thinking`, `chat_system_no_thinking` | — | «Reasoning effort is set to high.» / «… off.» |
///
/// `chat_assistant_*` va tras `<|im_start|>assistant\n`, con presupuesto para pensar o sin
/// él; `chat_system_*`, si está, es un turno `system` al principio de la conversación, como
/// hace el codificador de referencia del Qwen4 (`encoding_qwen4.py`). Se comprueba que la
/// plantilla, si viene, escribe esas marcas: si no, mejor parar que guardar otras.
pub fn chat_marks(qwen4: bool, template: Option<&[u8]>) -> Result<Vec<(&'static str, &'static str)>> {
    let mut marks = vec![
        ("chat_turn_open", "<|im_start|>"), ("chat_turn_close", "<|im_end|>"), ("chat_assistant_role", "assistant"),
        ("chat_think_open", "<think>"), ("chat_think_close", "</think>"),
    ];
    let checks: &[&str] = if qwen4 {
        marks.extend([("chat_assistant_thinking", "<think>"), ("chat_assistant_no_thinking", "<think></think>"),
            ("chat_system_thinking", "Reasoning effort is set to high."),
            ("chat_system_no_thinking", "Reasoning effort is set to off.")]);
        &["<|im_start|>", "<|im_end|>", "'<think>'", "'</think>'", "Reasoning effort is set to "]
    } else {
        marks.extend([("chat_assistant_thinking", "<think>\n"), ("chat_assistant_no_thinking", "<think>\n\n</think>\n\n")]);
        &["<|im_start|>", "<|im_end|>", "<think>\\n\\n</think>\\n\\n", "<think>\\n"]
    };
    if let Some(template) = template {
        let text = String::from_utf8_lossy(template);
        for check in checks {
            ensure!(text.contains(check), "la plantilla no escribe {check}: las marcas del chat no serían las suyas");
        }
    }
    Ok(marks)
}

/// Los tipos de capa en una letra cada uno: `l` lineal (DeltaNet), `a` atención.
pub fn layer_letters(text: &serde_json::Value) -> Result<String> {
    let types = text["layer_types"].as_array().context("falta layer_types")?;
    types.iter().map(|t| match t.as_str() {
        Some("linear_attention") => Ok('l'),
        Some("full_attention") | Some("indexed_attention") => Ok('a'),
        other => bail!("tipo de capa desconocido: {other:?}"),
    }).collect()
}

/// Cuántos tensores de texto tiene que haber: 14 por capa lineal, 11 por capa de atención,
/// más el embedding y la norma final. Con MoE cada capa cambia su MLP de 3 tensores por 7
/// (enrutador, dos de expertos, tres del experto compartido y su puerta). La cabeza cuenta
/// si no se comparte con el embedding.
pub fn expected_tensors(letters: &str, moe: bool, tied: bool) -> usize {
    let per_layer_extra = if moe { 4 } else { 0 };
    2 + usize::from(!tied) + letters.chars().map(|c| (if c == 'l' { 14 } else { 11 }) + per_layer_extra).sum::<usize>()
}

/// Lo mismo en el Qwen4: cada capa pierde sus dos normas y gana dos mezcladores de cuatro
/// tensores, las de atención el indexador (tres), y la norma final deja su sitio al último
/// mezclador (tres). Cada capa con PLE suma sus seis tensores y la tabla, ya juntada.
pub fn expected_tensors_qwen4(letters: &str, tied: bool, ple_layers: usize) -> usize {
    expected_tensors(letters, true, tied) - 1 + 3
        + letters.chars().map(|c| 6 + if c == 'a' { 3 } else { 0 }).sum::<usize>()
        + 7 * ple_layers
}

/// Las capas con PLE (desde 0) de un Qwen4. La configuración las cuenta desde 1.
pub fn ple_layers(text: &serde_json::Value) -> Result<Vec<usize>> {
    let Some(ids) = text["ple_layer_ids"].as_array() else { return Ok(vec![]) };
    ids.iter().map(|v| v.as_u64().filter(|&i| i >= 1).map(|i| i as usize - 1).context("ple_layer_ids desde 1")).collect()
}

/// Un trozo de la tabla de n-gramas: `…layers.N.ple.ple_embedding.ngram_embedding.shard_K.weight`.
fn ple_shard(name: &str) -> Option<(i32, usize)> {
    let rest = name.strip_prefix("model.language_model.layers.")?;
    let (layer, part) = rest.split_once('.')?;
    let k = part.strip_prefix("ple.ple_embedding.ngram_embedding.shard_")?.strip_suffix(".weight")?;
    Some((layer.parse().ok()?, k.parse().ok()?))
}

/// Los enteros de 64 bits de la PLE (multiplicadores del hash, tamaños y desplazamientos de las
/// cabezas): `…layers.N.ple.ple_embedding.<clave>`.
fn ple_buffer(name: &str) -> Option<(i32, &str)> {
    let rest = name.strip_prefix("model.language_model.layers.")?;
    let (layer, part) = rest.split_once('.')?;
    let key = part.strip_prefix("ple.ple_embedding.")?;
    if !matches!(key, "layer_multipliers" | "ngram_heads_vocab_sizes" | "ngram_heads_offsets") { return None; }
    Some((layer.parse().ok()?, key))
}

/// El tokenizer HTF y la carpeta de la plantilla. El Qwen4 no trae `tokenizer.json` en la raíz:
/// su referencia es `encoding_qwen4.py` (tiktoken) y el tokenizer y la plantilla Jinja de
/// siempre van en `tokenizer-compat/`. Entonces se juntan en una carpeta de paso esos ficheros
/// con `config.json` y `generation_config.json` de la raíz, que dicen los tokens de fin.
fn tokenizer_and_template(model: &Path) -> Result<(Vec<u8>, std::path::PathBuf)> {
    let compat = model.join("tokenizer-compat");
    if model.join("tokenizer.json").exists() || !compat.join("tokenizer.json").exists() {
        return Ok((crate::htf::build_htf(model)?, model.to_path_buf()));
    }
    let staging = std::env::temp_dir().join(format!("hnf10-tokenizer-{}", std::process::id()));
    std::fs::create_dir_all(&staging)?;
    let built = (|| -> Result<Vec<u8>> {
        for entry in std::fs::read_dir(&compat)? {
            let path = entry?.path();
            if path.is_file() { std::fs::copy(&path, staging.join(path.file_name().unwrap()))?; }
        }
        for name in ["config.json", "generation_config.json"] {
            if model.join(name).exists() { std::fs::copy(model.join(name), staging.join(name))?; }
        }
        crate::htf::build_htf(&staging)
    })();
    std::fs::remove_dir_all(&staging).ok();
    Ok((built?, compat))
}

pub(crate) fn source_f32(raw: &[u8], dtype: &str, i: usize) -> f32 {
    match dtype {
        "F32" => f32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap()),
        "BF16" => bf16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]).to_f32(),
        _ => f16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]).to_f32(),
    }
}

pub(crate) struct Planned {
    pub(crate) canonical: String, pub(crate) source: String, pub(crate) layer: i32, pub(crate) shape: Vec<usize>,
    pub(crate) change: Change, pub(crate) dtype: &'static str, pub(crate) bytes: u64,
    /// Si el tensor viene en trozos que se juntan por filas, sus nombres en orden.
    pub(crate) parts: Vec<String>,
}

/// Escribe el tensor en FP16. Devuelve cuántos valores no caben exactos en FP16, para dejarlo
/// dicho en la procedencia: BF16 tiene más exponente y menos mantisa que FP16.
pub(crate) fn emit(w: &mut dyn Write, t: &Planned, raw: &[u8], dtype: &str, imp: &[f32]) -> Result<u64> {
    let elements: usize = t.shape.iter().product();
    let width = if dtype == "F32" { 4 } else { 2 };
    ensure!(raw.len() == elements * width, "{}: bytes de origen que no cuadran", t.canonical);
    if t.dtype != "fp16" {
        ensure!(t.change == Change::None, "{}: una norma no se cuantiza", t.canonical);
        let row = *t.shape.last().context("forma vacía")?;
        // Con importancia por experto, cada tanda es un experto entero y lleva la suya.
        let per_expert = t.shape.len() == 3 && imp.len() == t.shape[0] * row;
        ensure!(imp.is_empty() || imp.len() == row || per_expert, "{}: importancia de {} valores", t.canonical, imp.len());
        let batch = if per_expert { t.shape[1] * row } else { row * ROWS_PER_BATCH };
        for start in (0..elements).step_by(batch) {
            let imp = if per_expert { let e = start / batch; &imp[e * row..(e + 1) * row] } else { imp };
            // Pasar a f32 en paralelo: hecho en serie era lo que frenaba la conversión del
            // 35B, con los cuantizadores (que ya van en paralelo) esperando.
            let values: Vec<f32> = (start..elements.min(start + batch)).into_par_iter().map(|i| source_f32(raw, dtype, i)).collect();
            ensure!(values.par_iter().all(|v| v.is_finite()), "{}: valores no finitos", t.canonical);
            match t.dtype {
                "hq8" => w.write_all(&crate::hqs::quantize_hq8(&values))?,
                "hq52" if imp.is_empty() => w.write_all(&crate::hqs::quantize_hq52(&values))?,
                "hq52" => w.write_all(&crate::hqs::quantize_hq52_weighted(&values, row, imp)?)?,
                "q8_b32" | "iq4nl_b32" => w.write_all(&crate::hqs::b32::quantize(t.dtype, &values))?,
                "hq31_g16" if imp.is_empty() => w.write_all(&crate::hqs::g16::quantize(&values))?,
                "hq31_g16" => w.write_all(&crate::hqs::g16::quantize_weighted(&values, row, imp)?)?,
                // Sin calibrar (`imp` vacía), importancia 1 en todas las columnas.
                _ => w.write_all(&crate::hqs::v4::quantize(&values, row, imp)?)?,
            }
        }
        return Ok(0);
    }
    let mut inexact = 0u64;
    let mut bytes = Vec::with_capacity(elements.min(1 << 20) * 2);
    for i in 0..elements {
        let mut v = source_f32(raw, dtype, i);
        ensure!(v.is_finite(), "{}: valores no finitos", t.canonical);
        if t.change == Change::PlusOne { v += 1.0; }
        let y = f16::from_f32(v);
        ensure!(y.is_finite(), "{}: valor fuera de FP16", t.canonical);
        if y.to_f32() != v { inexact += 1; }
        bytes.extend_from_slice(&y.to_le_bytes());
        if bytes.len() >= 1 << 21 { w.write_all(&bytes)?; bytes.clear(); }
    }
    w.write_all(&bytes)?;
    Ok(inexact)
}

pub(crate) struct Hashing<'a> {
    pub(crate) inner: &'a mut dyn Write, pub(crate) state: xxhash_rust::xxh3::Xxh3, pub(crate) written: u64,
}
impl Write for Hashing<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?; self.state.update(&buf[..n]); self.written += n as u64; Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> { self.inner.flush() }
}

/// La configuración de texto que entiende el motor. `arch` es `qwen2` porque el camino general
/// es el suyo; lo que distingue a la familia va en las propiedades.
fn text_hints(text: &serde_json::Value, vocab: usize) -> Result<serde_json::Value> {
    let field = |key: &str| text[key].as_u64().with_context(|| format!("falta {key}"));
    let rope = &text["rope_parameters"];
    Ok(json!({
        "arch": "qwen2", "dtype": "fp16",
        "num_hidden_layers": field("num_hidden_layers")?, "hidden_size": field("hidden_size")?,
        // En un MoE la MLP densa de la capa es el experto compartido.
        "intermediate_size": field(if text["num_experts"].is_null() { "intermediate_size" } else { "shared_expert_intermediate_size" })?,
        "vocab_size": vocab,
        "num_attention_heads": field("num_attention_heads")?, "num_key_value_heads": field("num_key_value_heads")?,
        "head_dim": field("head_dim")?, "attention_type": "gqa", "attention_bias": false,
        "qkv_layout": "separate", "use_qk_norm": true, "parallel_attention": false, "kv_layout": "BHSD",
        "mlp_type": "swiglu", "mlp_activation": "silu", "mlp_bias": false,
        "norm_type": "rmsnorm", "norm_bias": false, "rms_norm_eps": text["rms_norm_eps"].as_f64().context("falta rms_norm_eps")?,
        "pre_norm": true, "final_norm": true,
        "rope_type": "default", "rope_theta": rope["rope_theta"].as_f64().context("falta rope_theta")?,
        "partial_rotary_factor": rope["partial_rotary_factor"].as_f64().unwrap_or(1.0),
        "rope_dim": field("head_dim")?, "rope_partial": rope["partial_rotary_factor"].as_f64().unwrap_or(1.0) < 1.0,
        "rope_interleaved": false,
        "tie_word_embeddings": text["tie_word_embeddings"].as_bool().unwrap_or(false),
        "embedding_bias": false, "lm_head_bias": false,
        "max_position_embeddings": field("max_position_embeddings")?,
        "moe_enabled": false,
        "supports_flash_attention": false, "supports_paged_attention": false, "supports_sdpa": false
    }))
}

pub fn convert(o: &Options) -> Result<[u8; 16]> {
    ensure!(!o.out.exists(), "{} ya existe", o.out.display());
    let root: serde_json::Value = serde_json::from_slice(&std::fs::read(o.model.join("config.json"))?)?;
    ensure!(root["model_type"] == "qwen3_5" || root["model_type"] == "qwen3_5_moe" || root["model_type"] == "qwen4_moe",
        "requiere un checkpoint de la familia Qwen3.5 o Qwen4 (model_type qwen3_5, qwen3_5_moe o qwen4_moe)");
    let qwen4 = root["model_type"] == "qwen4_moe";
    let text = &root["text_config"];
    let moe = !text["num_experts"].is_null();
    ensure!(!qwen4 || moe, "el Qwen4 que se conoce es MoE");
    let ple = if qwen4 { ple_layers(text)? } else { vec![] };
    let tied = text["tie_word_embeddings"].as_bool().unwrap_or(false);
    let letters = layer_letters(text)?;
    ensure!(letters.len() as u64 == text["num_hidden_layers"].as_u64().unwrap_or(0), "layer_types no cuadra con num_hidden_layers");
    let reader = SafetensorReader::from_folder(o.model)?;

    let mut plan = Vec::new();
    // La tabla de n-gramas de cada capa con PLE, por trozos, y sus enteros de 64 bits.
    let mut shards: std::collections::BTreeMap<i32, Vec<(usize, String)>> = Default::default();
    let mut buffers: std::collections::BTreeMap<(i32, String), Vec<i64>> = Default::default();
    for (name, info) in reader.iter_tensors() {
        if tied && name == "lm_head.weight" { continue; }
        if qwen4 {
            if let Some((layer, k)) = ple_shard(name) { shards.entry(layer).or_default().push((k, name.to_string())); continue; }
            if let Some((layer, key)) = ple_buffer(name) {
                ensure!(info.dtype == "I64" && info.shape.len() == 1, "{name}: se esperaban enteros de 64 bits");
                let raw = reader.read_raw(name)?;
                buffers.insert((layer, key.to_string()),
                    raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect());
                continue;
            }
        }
        let mapped = if o.mtp && name.starts_with("mtp.") {
            Some(map_mtp(name).with_context(|| format!("{name}: tensor del MTP que esta conversión no conoce"))?)
        } else { map_tensor(name) };
        let Some(m) = mapped else {
            ensure!(skipped(name), "{name}: tensor que esta conversión no conoce");
            continue;
        };
        ensure!(["BF16", "F16", "F32"].contains(&info.dtype.as_str()), "{name}: dtype {} no admitido", info.dtype);
        // La convolución trae una dimensión de un canal que no dice nada: [C, 1, K] -> [C, K].
        let shape: Vec<usize> = if m.canonical.ends_with("lin.conv.weight") || m.canonical.ends_with("ple.conv.weight") {
            ensure!(info.shape.len() == 3 && info.shape[1] == 1, "{name}: se esperaba [C, 1, K]");
            vec![info.shape[0], info.shape[2]]
        } else { info.shape.clone() };
        let elements: u64 = shape.iter().map(|&d| d as u64).product();
        let mut dtype = o.levels.of(&m.canonical, &shape)?;
        if m.canonical.ends_with("moe.experts.down.weight") && o.experts_down_hq52.contains(&(m.layer as usize)) {
            ensure!(dtype == crate::hqs::v4::DTYPE, "--experts-down-hq52 pide los expertos en HQ44 (experts=hq44)");
            dtype = "hq52";
        }
        plan.push(Planned { canonical: format!("text.{}", m.canonical), source: name.to_string(), layer: m.layer,
            shape, change: if m.plus_one { Change::PlusOne } else { Change::None }, dtype, bytes: stored_bytes(dtype, elements),
            parts: vec![] });
    }
    // Cada tabla de n-gramas, juntada por filas en el orden de sus trozos. El motor la deja
    // fuera de la VRAM (mapeada del fichero si la GPU puede) y lee solo sus filas.
    ensure!(shards.keys().map(|&l| l as usize).collect::<Vec<_>>() == ple, "las tablas de n-gramas no cuadran con ple_layer_ids");
    for (layer, mut parts) in shards {
        parts.sort();
        ensure!(parts.iter().enumerate().all(|(i, (k, _))| *k == i), "capa {layer}: trozos de la tabla de n-gramas que faltan");
        let mut rows = 0usize;
        let mut cols = 0usize;
        for (_, name) in &parts {
            let info = reader.tensor_info(name).unwrap();
            ensure!(["BF16", "F16", "F32"].contains(&info.dtype.as_str()) && info.shape.len() == 2, "{name}: se esperaba [filas, columnas]");
            ensure!(cols == 0 || info.shape[1] == cols, "{name}: columnas distintas entre trozos");
            rows += info.shape[0];
            cols = info.shape[1];
        }
        let canonical = format!("layer{layer}.ple.ngram_table.weight");
        let shape = vec![rows, cols];
        let dtype = o.levels.of(&canonical, &shape)?;
        plan.push(Planned { canonical: format!("text.{canonical}"), source: parts[0].1.clone(), layer, shape, change: Change::None,
            dtype, bytes: stored_bytes(dtype, (rows * cols) as u64), parts: parts.into_iter().map(|(_, n)| n).collect() });
    }
    plan.sort_by(|a, b| (a.layer, &a.canonical).cmp(&(b.layer, &b.canonical)));
    ensure!(!o.mtp || qwen4, "--mtp es del Qwen4");
    let expected = if qwen4 { expected_tensors_qwen4(&letters, tied, ple.len()) } else { expected_tensors(&letters, moe, tied) }
        + if o.mtp { MTP_TENSORS } else { 0 };
    ensure!(plan.len() == expected, "{} tensores de texto y se esperaban {expected}", plan.len());
    ensure!(o.experts_down_hq52.is_empty() || moe, "--experts-down-hq52 es de los modelos MoE");
    ensure!(o.experts_down_hq52.iter().all(|&l| l < letters.len()),
        "--experts-down-hq52 nombra una capa que el modelo no tiene (tiene {})", letters.len());
    for (i, letter) in letters.chars().enumerate() {
        let has = |suffix: &str| plan.iter().any(|t| t.canonical == format!("text.layer{i}.{suffix}"));
        let ok = if letter == 'l' { has("lin.qkv.weight") && !has("attn.q_proj.weight") } else { has("attn.q_proj.weight") && !has("lin.qkv.weight") };
        ensure!(ok, "la capa {i} no trae los tensores de su tipo ({letter})");
        ensure!(has("moe.router.weight") == moe && has("moe.experts.gate_up.weight") == moe && has("mlp.down.weight"),
            "la capa {i} no trae la MLP que dice la configuración");
        if qwen4 {
            ensure!(has("hc_attn.inject.weight") && has("hc_mlp.inject.weight") && !has("ln_attn_in.weight"),
                "la capa {i} no trae sus hyper-connections");
            ensure!(has("ple.ngram_table.weight") == ple.contains(&i) && has("ple.key.weight") == ple.contains(&i),
                "la capa {i} no trae la PLE que dice la configuración");
        }
    }

    let embedding = plan.iter().find(|t| t.canonical == "text.token_embedding.weight").context("falta el embedding")?;
    let mut hints = text_hints(text, embedding.shape[0])?;
    // En el Qwen4 no hay norma final: la hace el último mezclador de las hyper-connections.
    if qwen4 { hints["final_norm"] = json!(false); }
    let config = build_execution_hints_binary(&hints)?;
    let (tokenizer, template_dir) = tokenizer_and_template(o.model)?;
    ensure!(tokenizer.len() > 64, "falta el tokenizer");
    let template = std::fs::read(template_dir.join("chat_template.jinja")).ok();
    let base_id = crate::base_id::compute(o.model)?;

    let mut layout = Vec::with_capacity(plan.len());
    let mut end = 0u64;
    for t in &plan { let at = align_up(end, TENSOR_ALIGN); layout.push(at); end = at + t.bytes; }
    let text_size = end;

    let mut hashes = Vec::with_capacity(plan.len());
    let mut inexact = 0u64;
    let mut builder = Builder::create(o.out)?;
    let (text_at, _) = builder.payload(text_size, 4096, |w| {
        let mut written = 0u64;
        for (t, &at) in plan.iter().zip(&layout) {
            w.write_all(&vec![0u8; (at - written) as usize])?;
            let mut hashing = Hashing { inner: &mut *w, state: xxhash_rust::xxh3::Xxh3::new(), written: 0 };
            let source_hash = if t.parts.is_empty() {
                let info = reader.tensor_info(&t.source).unwrap();
                let raw = reader.read_raw(&t.source)?;
                inexact += emit(&mut hashing, t, raw, &info.dtype, &importance_for(o.importance, t)?)?;
                xxhash_rust::xxh3::xxh3_64(raw)
            } else {
                // Trozo a trozo, como si fueran filas seguidas de un solo tensor.
                let mut source = xxhash_rust::xxh3::Xxh3::new();
                for name in &t.parts {
                    let info = reader.tensor_info(name).unwrap();
                    let raw = reader.read_raw(name)?;
                    let elements = (info.shape[0] * info.shape[1]) as u64;
                    let part = Planned { canonical: t.canonical.clone(), source: name.clone(), layer: t.layer,
                        shape: info.shape.clone(), change: t.change, dtype: t.dtype, bytes: stored_bytes(t.dtype, elements), parts: vec![] };
                    inexact += emit(&mut hashing, &part, raw, &info.dtype, &[])?;
                    source.update(raw);
                }
                source.digest()
            };
            ensure!(hashing.written == t.bytes, "{}: {} bytes escritos, {} previstos", t.canonical, hashing.written, t.bytes);
            hashes.push((hashing.state.digest128().to_le_bytes(), source_hash));
            written = at + t.bytes;
        }
        Ok(())
    })?;
    let (tok_at, tok_hash) = builder.payload(tokenizer.len() as u64, 4096, |w| { w.write_all(&tokenizer)?; Ok(()) })?;
    let (cfg_at, cfg_hash) = builder.payload(config.len() as u64, 4096, |w| { w.write_all(&config)?; Ok(()) })?;
    let tpl = match &template {
        Some(bytes) => Some(builder.payload(bytes.len() as u64, 4096, |w| { w.write_all(bytes)?; Ok(()) })?),
        None => None,
    };

    // La torre visual, si se pide: un payload aparte, todo en FP16. Son 0,9 GB en el 35B y
    // el motor la deja en RAM, así que cuantizarla no ahorraría VRAM.
    let mut vision_plan: Vec<Planned> = Vec::new();
    let mut vision_layout = Vec::new();
    let mut vision_hashes = Vec::new();
    let mut vision_at = 0u64;
    let mut vision_size = 0u64;
    if o.vision {
        let depth = root["vision_config"]["depth"].as_u64().context("falta vision_config.depth")? as usize;
        for (name, info) in reader.iter_tensors() {
            let Some((canonical, layer)) = map_vision(name) else {
                ensure!(!name.starts_with("model.visual."), "{name}: tensor de visión que esta conversión no conoce");
                continue;
            };
            ensure!(["BF16", "F16", "F32"].contains(&info.dtype.as_str()), "{name}: dtype {} no admitido", info.dtype);
            // La convolución de parches [W, 3, 2, 16, 16] es una lineal sobre el parche aplanado.
            let shape: Vec<usize> = if canonical == "vision.patch_embed.weight" {
                vec![info.shape[0], info.shape[1..].iter().product()]
            } else { info.shape.clone() };
            let elements: u64 = shape.iter().map(|&d| d as u64).product();
            vision_plan.push(Planned { canonical, source: name.to_string(), layer, shape, change: Change::None,
                dtype: "fp16", bytes: elements * 2, parts: vec![] });
        }
        vision_plan.sort_by(|a, b| (a.layer, &a.canonical).cmp(&(b.layer, &b.canonical)));
        ensure!(vision_plan.len() == 9 + 12 * depth, "{} tensores de visión y se esperaban {}", vision_plan.len(), 9 + 12 * depth);
        let mut end = 0u64;
        for t in &vision_plan { let at = align_up(end, TENSOR_ALIGN); vision_layout.push(at); end = at + t.bytes; }
        vision_size = end;
        let (at, _) = builder.payload(vision_size, 4096, |w| {
            let mut written = 0u64;
            for (t, &at) in vision_plan.iter().zip(&vision_layout) {
                w.write_all(&vec![0u8; (at - written) as usize])?;
                let info = reader.tensor_info(&t.source).unwrap();
                let raw = reader.read_raw(&t.source)?;
                let mut hashing = Hashing { inner: &mut *w, state: xxhash_rust::xxh3::Xxh3::new(), written: 0 };
                inexact += emit(&mut hashing, t, raw, &info.dtype, &[])?;
                ensure!(hashing.written == t.bytes, "{}: {} bytes escritos, {} previstos", t.canonical, hashing.written, t.bytes);
                vision_hashes.push((hashing.state.digest128().to_le_bytes(), xxhash_rust::xxh3::xxh3_64(raw)));
                written = at + t.bytes;
            }
            Ok(())
        })?;
        vision_at = at;
    }

    let mut md = Metadata::default();
    let mut weight_bytes = 0;
    for (i, t) in plan.iter().enumerate() {
        md.tensors.push(Tensor { name: t.canonical.clone(), component: 1, layer: t.layer, dtype: t.dtype.into(),
            shape: t.shape.iter().map(|&d| d as u64).collect(), logical_last: *t.shape.last().unwrap() as u64,
            offset: text_at + layout[i], size: t.bytes,
            experts: if t.canonical.contains(".moe.experts.") { u32::try_from(t.shape[0])? } else { 0 }, hash: hashes[i].0,
            source: t.source.clone(), source_hash: hashes[i].1 });
        weight_bytes += t.bytes;
    }
    let n = md.tensors.len() as u32;
    let component = |id, kind, required, name: &str, offset, size, first, count, weight, hash| Component {
        id, kind, required, name: name.into(), payload_offset: offset, payload_size: size, alignment: 4096, weight_bytes: weight,
        memory: None, first_tensor: first, tensor_count: count, depends_on: None, composite: [0; 16], bytes_hash: hash };
    md.components.push(component(1, kind::TEXT, true, "texto", text_at, text_size, 0, n, weight_bytes, [0; 16]));
    md.components.push(component(2, kind::TOKENIZER, true, "tokenizer HTF3", tok_at, tokenizer.len() as u64, n, 0, 0, tok_hash));
    md.components.push(component(3, kind::CONFIG, true, "configuración TNIH", cfg_at, config.len() as u64, n, 0, 0, cfg_hash));
    if let (Some((at, hash)), Some(bytes)) = (tpl, &template) {
        md.components.push(component(4, kind::TEMPLATE, false, "chat_template.jinja", at, bytes.len() as u64, n, 0, 0, hash));
    }
    if o.vision {
        let first = md.tensors.len() as u32;
        for (i, t) in vision_plan.iter().enumerate() {
            md.tensors.push(Tensor { name: t.canonical.clone(), component: 5, layer: t.layer, dtype: "fp16".into(),
                shape: t.shape.iter().map(|&d| d as u64).collect(), logical_last: *t.shape.last().unwrap() as u64,
                offset: vision_at + vision_layout[i], size: t.bytes, experts: 0, hash: vision_hashes[i].0,
                source: t.source.clone(), source_hash: vision_hashes[i].1 });
        }
        md.components.push(Component { id: 5, kind: kind::VISION, required: false, name: "visión Qwen3.5".into(),
            payload_offset: vision_at, payload_size: vision_size, alignment: 4096,
            weight_bytes: vision_plan.iter().map(|t| t.bytes).sum(), memory: None, first_tensor: first,
            tensor_count: vision_plan.len() as u32, depends_on: Some(1), composite: [0; 16], bytes_hash: [0; 16] });
    }
    // Lo que distingue a la familia y la configuración binaria no trae.
    let integer = |key: &str| -> Result<Value> { Ok(Value::Int(text[key].as_i64().with_context(|| format!("falta {key}"))?)) };
    let mut properties = vec![
        ("layer_types", Value::Str(letters.clone())),
        ("linear_num_key_heads", integer("linear_num_key_heads")?),
        ("linear_num_value_heads", integer("linear_num_value_heads")?),
        ("linear_key_head_dim", integer("linear_key_head_dim")?),
        ("linear_value_head_dim", integer("linear_value_head_dim")?),
        ("linear_conv_kernel", integer("linear_conv_kernel_dim")?),
        // El Qwen4 no trae la clave: su atención siempre lleva puerta.
        ("attn_output_gate", Value::Bool(qwen4 || text["attn_output_gate"].as_bool().unwrap_or(false))),
    ];
    if o.vision {
        // La geometría de la torre y los tokens que marcan una imagen en el texto.
        let vision = &root["vision_config"];
        let of = |from: &serde_json::Value, key: &str| -> Result<Value> {
            Ok(Value::Int(from[key].as_i64().with_context(|| format!("falta {key}"))?))
        };
        properties.push(("vision_family", Value::Str("qwen3_5".into())));
        for (property, key) in [("vision_depth", "depth"), ("vision_hidden_size", "hidden_size"),
            ("vision_num_heads", "num_heads"), ("vision_intermediate_size", "intermediate_size"),
            ("vision_patch_size", "patch_size"), ("vision_spatial_merge_size", "spatial_merge_size"),
            ("vision_temporal_patch_size", "temporal_patch_size"), ("vision_out_hidden_size", "out_hidden_size"),
            ("vision_num_position_embeddings", "num_position_embeddings")] {
            properties.push((property, of(vision, key)?));
        }
        for key in ["image_token_id", "vision_start_token_id", "vision_end_token_id"] {
            properties.push((key, of(&root, key)?));
        }
    }
    // Cómo escribe el motor una conversación cuando no le llega ya formateada con la plantilla.
    for (key, value) in chat_marks(qwen4, template.as_deref())? {
        properties.push((key, Value::Str(value.into())));
    }
    // Lo que el prompt lleva en el sitio de una imagen, con o sin visión: es de la plantilla.
    properties.push(crate::chat::mark("chat_image", crate::chat::QWEN_IMAGE, template.as_deref())?);
    if qwen4 {
        // Lo del Qwen4 que el motor necesita y no se ve en los tensores.
        let listed = |values: &[i64]| Value::Str(values.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","));
        let eos = text["eos_token_id"].as_i64().or_else(|| text["eos_token_id"][0].as_i64()).context("falta eos_token_id")?;
        properties.push(("hc_count", integer("hc_count")?));
        properties.push(("linear_output_gate", Value::Str(text["output_gate_type"].as_str().unwrap_or("silu").into())));
        for (property, key) in [("indexer_n_heads", "indexer_n_heads"), ("indexer_head_dim", "indexer_head_dim"),
            ("indexer_budget", "indexer_budget"), ("indexer_compress_ratio", "indexer_compress_ratio")] {
            properties.push((property, integer(key)?));
        }
        ensure!(ple.len() <= 1, "el motor admite una sola capa con PLE y aquí hay {}", ple.len());
        if let Some(&layer) = ple.first() {
            let buffer = |key: &str| buffers.get(&(layer as i32, key.to_string())).cloned()
                .with_context(|| format!("falta ple_embedding.{key} de la capa {layer}"));
            let (multipliers, sizes, offsets) = (buffer("layer_multipliers")?, buffer("ngram_heads_vocab_sizes")?, buffer("ngram_heads_offsets")?);
            let ngram = text["ngram_size"].as_i64().context("falta ngram_size")?;
            let heads = text["heads_per_ngram"].as_i64().context("falta heads_per_ngram")?;
            ensure!(multipliers.len() as i64 == ngram && sizes.len() as i64 == (ngram - 1) * heads && offsets.len() == sizes.len(),
                "los enteros de la PLE no cuadran con ngram_size y heads_per_ngram");
            let table = plan.iter().find(|t| t.canonical == format!("text.layer{layer}.ple.ngram_table.weight")).unwrap();
            ensure!(offsets.iter().zip(&sizes).all(|(o, s)| (o + s) as usize <= table.shape[0]), "la tabla de n-gramas es corta");
            properties.push(("ple_layer", Value::Int(layer as i64)));
            properties.push(("ple_ngram_size", Value::Int(ngram)));
            properties.push(("ple_heads_per_ngram", Value::Int(heads)));
            properties.push(("ple_conv_kernel", integer("ple_conv_kernel_size")?));
            properties.push(("ple_eos_token_id", Value::Int(eos)));
            properties.push(("ple_image_token_id", Value::Int(root["image_token_id"].as_i64().context("falta image_token_id")?)));
            properties.push(("ple_layer_multipliers", listed(&multipliers)));
            properties.push(("ple_head_vocab_sizes", listed(&sizes)));
            properties.push(("ple_head_offsets", listed(&offsets)));
        }
    }
    if moe {
        properties.push(("moe_experts", integer("num_experts")?));
        properties.push(("moe_top_k", integer("num_experts_per_tok")?));
        properties.push(("moe_intermediate", integer("moe_intermediate_size")?));
    }
    for (key, value) in properties {
        md.properties.push((3, Property { key: key.into(), value }));
    }
    for i in 0..md.components.len() { md.components[i].composite = md.composite(&md.components[i]); }

    let identity = md.identity();
    md.provenance.push(Step { kind: step::CONVERT, state: step::COMPLETE, tool: "hnf10 convert".into(),
        version: env!("CARGO_PKG_VERSION").into(), commit: o.commit.into(), input: [0; 16], output: identity,
        calibration: String::new(), touched: vec![], params: vec![
            Property { key: "family".into(), value: Value::Str(if qwen4 { "qwen4_moe" } else { "qwen3_5" }.into()) },
            Property { key: "profile".into(), value: Value::Str(o.levels.describe()) },
            Property { key: "norms".into(), value: Value::Str("stored as 1 + weight".into()) },
            Property { key: "fp16_inexact_values".into(), value: Value::Int(inexact as i64) },
            Property { key: "base_id".into(), value: Value::Str(base_id) },
            Property { key: "source_model".into(), value: Value::Str(o.model.display().to_string()) },
            Property { key: "calibration".into(), value: Value::Str(match o.importance {
                Some(d) => d.display().to_string(), None => "none".into() }) },
            Property { key: "experts_down_hq52".into(), value: Value::Str(
                o.experts_down_hq52.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(",")) },
        ] });
    builder.finish(md)?;

    let opened = open(o.out)?;
    ensure!(opened.header.identity == identity, "identidad distinta al reabrir");
    let bad = verify_tensors(o.out, &opened.metadata)?;
    ensure!(bad.is_empty(), "tensores que no cuadran: {bad:?}");
    Ok(identity)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_what_the_engine_already_knows_under_its_qwen3_names() {
        let m = map_tensor("model.language_model.layers.3.self_attn.q_proj.weight").unwrap();
        assert_eq!((m.canonical.as_str(), m.layer, m.plus_one), ("layer3.attn.q_proj.weight", 3, false));
        assert_eq!(map_tensor("model.language_model.layers.7.mlp.down_proj.weight").unwrap().canonical, "layer7.mlp.down.weight");
        assert_eq!(map_tensor("model.language_model.embed_tokens.weight").unwrap().canonical, "token_embedding.weight");
    }

    #[test]
    fn the_new_layer_goes_under_lin() {
        for (source, canonical) in [("in_proj_qkv.weight", "lin.qkv.weight"), ("in_proj_z.weight", "lin.z.weight"),
            ("in_proj_a.weight", "lin.a.weight"), ("in_proj_b.weight", "lin.b.weight"), ("conv1d.weight", "lin.conv.weight"),
            ("A_log", "lin.a_log"), ("dt_bias", "lin.dt_bias"), ("norm.weight", "lin.norm.weight"), ("out_proj.weight", "lin.out.weight")] {
            let m = map_tensor(&format!("model.language_model.layers.0.linear_attn.{source}")).unwrap();
            assert_eq!((m.canonical, m.plus_one), (format!("layer0.{canonical}"), false));
        }
    }

    #[test]
    fn zero_centred_norms_are_marked_and_the_gated_one_is_not() {
        for name in ["norm.weight", "layers.0.input_layernorm.weight", "layers.0.post_attention_layernorm.weight",
            "layers.3.self_attn.q_norm.weight", "layers.3.self_attn.k_norm.weight"] {
            assert!(map_tensor(&format!("model.language_model.{name}")).unwrap().plus_one, "{name}");
        }
        assert!(!map_tensor("model.language_model.layers.0.linear_attn.norm.weight").unwrap().plus_one);
    }

    #[test]
    fn mtp_maps_like_an_attention_layer_under_its_own_prefix() {
        let m = |name: &str| map_mtp(name).map(|m| (m.canonical, m.layer, m.plus_one));
        assert_eq!(m("mtp.fc_hidden.weight"), Some(("mtp.fc_hidden.weight".into(), -1, false)));
        assert_eq!(m("mtp.pre_fc_norm_hidden.weight"), Some(("mtp.norm_hidden.weight".into(), -1, true)));
        assert_eq!(m("mtp.hyper_connection_mixer.input_mix_weight_up.weight"), Some(("mtp.hc_out.up.weight".into(), -1, false)));
        assert_eq!(m("mtp.layers.0.self_attn.q_norm.weight"), Some(("mtp.attn.q_norm.weight".into(), -1, true)));
        assert_eq!(m("mtp.layers.0.mlp.experts.down_proj"), Some(("mtp.moe.experts.down.weight".into(), -1, false)));
        assert_eq!(m("mtp.layers.0.self_attn.indexer.index_qk_proj.weight"), Some(("mtp.attn.indexer.qk.weight".into(), -1, false)));
        assert_eq!(m("mtp.layers.1.self_attn.q_proj.weight"), None);
        assert_eq!(m("mtp.algo_nuevo.weight"), None);
    }

    #[test]
    fn mtp_parts_take_the_level_of_their_group() {
        let levels = Levels::parse("todo=hq44,attn=hq52,experts=hq44").unwrap();
        assert_eq!(levels.of("mtp.attn.q_proj.weight", &[8192, 2048]).unwrap(), "hq52");
        assert_eq!(levels.of("mtp.moe.experts.gate_up.weight", &[256, 1024, 2048]).unwrap(), "hq44");
        assert_eq!(levels.of("mtp.fc_hidden.weight", &[2048, 2048]).unwrap(), "fp16");
    }

    #[test]
    fn vision_and_mtp_are_left_out_on_purpose_and_anything_else_is_an_error() {
        for name in ["model.visual.blocks.0.attn.qkv.weight", "mtp.fc.weight", "mtp.layers.0.mlp.up_proj.weight"] {
            assert!(map_tensor(name).is_none() && skipped(name), "{name}");
        }
        assert!(map_tensor("model.language_model.layers.0.algo_nuevo.weight").is_none());
        assert!(!skipped("model.language_model.layers.0.algo_nuevo.weight"));
    }

    #[test]
    fn the_moe_router_is_not_mistaken_for_a_dense_gate() {
        let at = |part: &str| map_tensor(&format!("model.language_model.layers.2.mlp.{part}")).unwrap().canonical;
        assert_eq!(at("gate.weight"), "layer2.moe.router.weight");
        assert_eq!(at("gate_proj.weight"), "layer2.mlp.gate.weight");
        assert_eq!(at("shared_expert.gate_proj.weight"), "layer2.mlp.gate.weight");
        assert_eq!(at("shared_expert_gate.weight"), "layer2.moe.shared_gate.weight");
        assert_eq!(at("experts.gate_up_proj"), "layer2.moe.experts.gate_up.weight");
        assert_eq!(at("experts.down_proj"), "layer2.moe.experts.down.weight");
        assert_eq!(map_tensor("lm_head.weight").unwrap().canonical, "lm_head.weight");
    }

    #[test]
    fn each_group_takes_its_own_level_and_small_tensors_stay_in_fp16() {
        let levels = Levels::parse("todo=hq8,mlp=hq44,experts=hq44,head=hq52").unwrap();
        let of = |name: &str, shape: &[usize]| levels.of(name, shape).unwrap();
        assert_eq!(of("token_embedding.weight", &[1000, 1024]), "hq8");
        assert_eq!(of("lm_head.weight", &[1000, 1024]), "hq52");
        assert_eq!(of("layer3.attn.q_proj.weight", &[4096, 1024]), "hq8");
        assert_eq!(of("layer0.lin.qkv.weight", &[6144, 1024]), "hq8");
        assert_eq!(of("layer0.mlp.down.weight", &[1024, 3584]), crate::hqs::v4::DTYPE);
        assert_eq!(of("layer0.moe.experts.down.weight", &[256, 2048, 512]), crate::hqs::v4::DTYPE);
        for name in ["layer0.lin.a.weight", "layer0.lin.b.weight", "layer0.lin.conv.weight", "layer0.lin.a_log",
            "layer0.lin.norm.weight", "layer0.moe.router.weight", "layer0.moe.shared_gate.weight", "final_norm.weight"] {
            assert_eq!(of(name, &[16, 1024]), "fp16", "{name}");
        }
        assert_eq!(Levels::parse("").unwrap(), Levels::fp16());
        // «todo» no arrastra a los expertos: solo admiten fp16, hq44 o hq31_g16.
        assert_eq!(Levels::parse("todo=hq8").unwrap().experts, "fp16");
        assert!(Levels::parse("experts=hq8").is_err() && Levels::parse("experts=hq52").is_err());
        assert_eq!(Levels::parse("experts=hq31_g16").unwrap().experts, crate::hqs::g16::DTYPE);
        assert!(Levels::parse("mlp=q4").is_err() && Levels::parse("cosa=hq8").is_err());
        assert!(levels.of("layer0.mlp.down.weight", &[1024, 1000]).is_err());
    }

    #[test]
    fn vision_tensors_get_their_names_and_nothing_else_slips_in() {
        let at = |name: &str| map_vision(&format!("model.visual.{name}"));
        assert_eq!(at("patch_embed.proj.weight"), Some(("vision.patch_embed.weight".into(), -1)));
        assert_eq!(at("patch_embed.proj.bias"), Some(("vision.patch_embed.bias".into(), -1)));
        assert_eq!(at("pos_embed.weight"), Some(("vision.pos_embed.weight".into(), -1)));
        assert_eq!(at("blocks.7.norm1.bias"), Some(("vision.layer7.ln1.bias".into(), 7)));
        assert_eq!(at("blocks.7.attn.qkv.weight"), Some(("vision.layer7.attn.qkv.weight".into(), 7)));
        assert_eq!(at("blocks.11.mlp.linear_fc2.weight"), Some(("vision.layer11.mlp.fc2.weight".into(), 11)));
        assert_eq!(at("merger.linear_fc1.bias"), Some(("vision.merger.fc1.bias".into(), -1)));
        assert_eq!(at("merger.norm.weight"), Some(("vision.merger.norm.weight".into(), -1)));
        assert_eq!(at("blocks.0.algo.weight"), None);
        assert_eq!(at("pos_embed.bias"), None);
        assert_eq!(map_vision("model.language_model.norm.weight"), None);
    }

    #[test]
    fn layer_types_and_the_tensor_count() {
        let text = json!({"layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]});
        let letters = layer_letters(&text).unwrap();
        assert_eq!(letters, "llla");
        assert_eq!(expected_tensors(&letters, false, true), 2 + 3 * 14 + 11);
        assert_eq!(expected_tensors(&letters, true, false), 3 + 3 * 18 + 15);
        assert!(layer_letters(&json!({"layer_types": ["sliding_attention"]})).is_err());
    }

    #[test]
    fn chat_marks_are_those_of_each_template() {
        let get = |marks: &[(&str, &str)], key: &str| marks.iter().find(|(k, _)| *k == key).map(|(_, v)| v.to_string());
        let qwen36 = chat_marks(false, Some(br"{{- '<|im_start|>' + role }}{{- '<|im_end|>' }}{{- '<think>\n\n</think>\n\n' }}{{- '<think>\n' }}")).unwrap();
        assert_eq!(get(&qwen36, "chat_assistant_no_thinking").unwrap(), "<think>

</think>

");
        assert_eq!(get(&qwen36, "chat_system_thinking"), None);
        let qwen4 = chat_marks(true, Some(b"<|im_start|> <|im_end|> {{- '<think>' -}} {{- '</think>' -}} Reasoning effort is set to ")).unwrap();
        assert_eq!(get(&qwen4, "chat_assistant_thinking").unwrap(), "<think>");
        assert_eq!(get(&qwen4, "chat_system_no_thinking").unwrap(), "Reasoning effort is set to off.");
        // Una plantilla que no escribe esas marcas no se convierte con ellas.
        assert!(chat_marks(true, Some(b"<|im_start|> <|im_end|>")).is_err());
        assert!(chat_marks(false, None).is_ok());
    }

    #[test]
    fn qwen4_names_and_the_tensor_count() {
        let at = |part: &str| map_tensor(&format!("model.language_model.layers.1.{part}")).unwrap();
        for (source, canonical, plus_one) in [
            ("attn_hyper_connection.hc_norm.weight", "hc_attn.norm.weight", true),
            ("attn_hyper_connection.input_mix_weight_down.weight", "hc_attn.down.weight", false),
            ("mlp_hyper_connection.input_mix_weight_up.weight", "hc_mlp.up.weight", false),
            ("mlp_hyper_connection.block_inject_weight.weight", "hc_mlp.inject.weight", false),
            ("ple.key_proj.weight", "ple.key.weight", false), ("ple.norm_conv.weight", "ple.norm_conv.weight", true),
            ("ple.conv1d.weight", "ple.conv.weight", false),
            ("self_attn.indexer.index_qk_proj.weight", "attn.indexer.qk.weight", false),
            ("self_attn.indexer.k_layernorm.weight", "attn.indexer.k_norm.weight", true)] {
            let m = at(source);
            assert_eq!((m.canonical, m.plus_one), (format!("layer1.{canonical}"), plus_one), "{source}");
        }
        let out = map_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight").unwrap();
        assert_eq!((out.canonical.as_str(), out.layer, out.plus_one), ("hc_out.norm.weight", -1, true));
        let shard = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_12.weight";
        assert_eq!(ple_shard(shard), Some((1, 12)));
        assert!(map_tensor(shard).is_none());
        assert_eq!(ple_buffer("model.language_model.layers.1.ple.ple_embedding.layer_multipliers"), Some((1, "layer_multipliers")));
        assert_eq!(ple_buffer("model.language_model.layers.1.ple.ple_embedding.otra_cosa"), None);
        let letters = layer_letters(&json!({"layer_types": ["linear_attention", "linear_attention", "linear_attention", "indexed_attention"]})).unwrap();
        assert_eq!(letters, "llla");
        // 3·18 + 15 por capa de antes, menos 2 normas y más 8 de mezcladores por capa, 3 del
        // indexador, embedding, cabeza y último mezclador, y la PLE (6 y la tabla).
        assert_eq!(expected_tensors_qwen4(&letters, false, 1), 3 * (18 - 2 + 8) + (15 - 2 + 8 + 3) + 2 + 3 + 7);
        assert_eq!(ple_layers(&json!({"ple_layer_ids": [2]})).unwrap(), vec![1]);
        assert!(ple_layers(&json!({"ple_layer_ids": [0]})).is_err());
    }

    #[test]
    fn plus_one_is_applied_when_writing_and_inexact_values_are_counted() {
        let t = Planned { canonical: "text.final_norm.weight".into(), source: String::new(), layer: -1, shape: vec![2], dtype: "fp16",
            change: Change::PlusOne, bytes: 4, parts: vec![] };
        let raw: Vec<u8> = [0.5f32, -0.25].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out = Vec::new();
        assert_eq!(emit(&mut out, &t, &raw, "F32", &[]).unwrap(), 0);
        let values: Vec<f32> = out.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect();
        assert_eq!(values, vec![1.5, 0.75]);
        let plain = Planned { change: Change::None, ..t };
        let raw: Vec<u8> = [0.1f32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let fine = Planned { shape: vec![1], bytes: 2, ..plain };
        assert_eq!(emit(&mut Vec::new(), &fine, &raw, "F32", &[]).unwrap(), 1);
    }

    #[test]
    fn experts_take_the_importance_of_their_own_expert() {
        let (experts, rows, cols) = (3usize, 4usize, 256usize);
        let values: Vec<f32> = (0..experts * rows * cols).map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0).collect();
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        // Cada experto con una importancia distinta: si se mezclaran, cambiarían los códigos.
        let imp: Vec<f32> = (0..experts * cols).map(|i| 1.0 + ((i / cols + 1) * (i % 7)) as f32).collect();
        let one = rows * cols;
        for dtype in ["hq44", "hq52"] {
            let t = Planned { canonical: "text.layer0.moe.experts.down.weight".into(), source: String::new(), layer: 0,
                shape: vec![experts, rows, cols], dtype, change: Change::None, bytes: stored_bytes(dtype, (experts * one) as u64),
                parts: vec![] };
            let mut out = Vec::new();
            emit(&mut out, &t, &raw, "F32", &imp).unwrap();
            let mut expected = Vec::new();
            for e in 0..experts {
                let (v, i) = (&values[e * one..(e + 1) * one], &imp[e * cols..(e + 1) * cols]);
                expected.extend(if dtype == "hq44" { crate::hqs::v4::quantize(v, cols, i).unwrap() }
                    else { crate::hqs::quantize_hq52_weighted(v, cols, i).unwrap() });
            }
            assert_eq!(out.len() as u64, t.bytes, "{dtype}");
            assert!(out == expected, "{dtype}: cada experto con su importancia");
            // Y no es lo mismo que la importancia del primer experto para todos.
            let mut first = Vec::new();
            emit(&mut first, &t, &raw, "F32", &imp[..cols]).unwrap();
            assert!(first != out, "{dtype}");
        }
    }
}
