//! Conversión de Wan 2.2 A14B (diffusers) con sus dos LoRA de 4 pasos a HNFv10: vídeo en 4 pasos fijos,
//! desde texto (T2V, `WanPipeline`) o desde una foto y texto (I2V, `WanImageToVideoPipeline`).
//!
//! | carpeta | componente | qué es |
//! |---|---|---|
//! | `text_encoder/` (UMT5-XXL, solo codificador) | TEXT `text.*` | el codificador del prompt |
//! | `transformer/` + LoRA `*high_noise*` | DIFFUSION `dit_high.*` | el DiT de mucho ruido: los dos primeros pasos |
//! | `transformer_2/` + LoRA `*low_noise*` | DIFFUSION `dit_low.*` | el de poco ruido: los dos últimos |
//! | `vae/` (`AutoencoderKLWan`, el de Wan 2.1) | AUTOENCODER `vae.*` | el decodificador y, en I2V, el codificador |
//!
//! más el tokenizer (Unigram, con sus puntuaciones) y la configuración TNIH.
//!
//! **Las LoRA van fusionadas** en todo lo que toquen (`wan22_lora.rs`): `W + up·down` en las diez lineales de
//! cada bloque y, en I2V, también en lo demás.
//!
//! **I2V**: el DiT recibe 36 canales, los 16 latentes con ruido y 20 fijos: la máscara (4: 1 en el cuadro de la
//! foto) y los 16 latentes de un vídeo con la foto en el primer cuadro y ceros detrás. De ahí el codificador del VAE.
//!
//! **Con poco disco**: mientras exista `transformer_2/PENDIENTE`, los pesos de ese DiT no se leen (su cabecera, lo
//! pequeño y el embebido del tiempo sí tienen que estar): se espera a que el fichero se rellene en su sitio.
//!
//! **La modulación va precalculada**, como en Qwen-Image-2512: los pasos son fijos (sigmas 1, 3/4,
//! 1/2 y 1/4 con desplazamiento 5) y cada DiT solo ve los suyos. `dit_X.blockN.mod` `[2, 6·dim]`
//! (shift, scale y gate de la atención; shift, scale y gate de la MLP) es `scale_shift_table` más
//! `time_proj(silu(temb))`; `dit_X.norm_out.mod` `[2, 2·dim]` (scale, shift), su tabla más `temb`.
//! El embebido del tiempo no va.
//!
//! **VAE**: el motor hace una convolución causal 3D como una 2D sobre los cuadros apilados como
//! canales, del más antiguo al actual: el núcleo `[salida, entrada, t, kh, kw]` se guarda
//! `[salida, t·entrada, kh, kw]`, con el tiempo por fuera de los canales.
//!
//! Lo demás que el motor necesita va en propiedades (`video_family` = `wan22`), ver docs/HNFV10.md §27.
use crate::file::{open, verify_tensors, Builder};
use crate::format::align_up;
use crate::hints::binary::build_execution_hints_binary;
use crate::metadata::{kind, step, Component, Metadata, Property, Step, Tensor, Value};
use crate::qimage2512::{planned, read_json, silu};
use crate::qwen35::{emit, Hashing, Planned, TENSOR_ALIGN};
use crate::wan22_lora;
use crate::SafetensorReader;
use anyhow::{bail, ensure, Context, Result};
use half::f16;
use rayon::prelude::*;
use serde_json::json;
use std::path::{Path, PathBuf};

/// El calendario para el que están destiladas las LoRA (flujos de lightx2v): pasos y desplazamiento.
pub const STEPS: usize = 4;
pub const SHIFT: f64 = 5.0;
/// Los DiT en el orden en que trabajan: carpeta, prefijo en el HNF y trozo del nombre de su LoRA.
const EXPERTS: [(&str, &str, &str); 2] = [("transformer", "dit_high", "high_noise"), ("transformer_2", "dit_low", "low_noise")];
/// La clase de diffusers del modelo que parte de una foto.
const IMAGE_PIPELINE: &str = "WanImageToVideoPipeline";
const STEPS_PER_EXPERT: usize = STEPS / EXPERTS.len();

pub struct Options<'a> {
    pub model: &'a Path,
    pub out: &'a Path,
    pub commit: &'a str,
    pub levels: Levels,
    /// La carpeta con las dos LoRA (`*high_noise*.safetensors` y `*low_noise*.safetensors`).
    pub lora: &'a Path,
    /// Carpeta con la importancia de las matrices de los DiT (`<nombre canónico>.f32`, un valor por columna), que
    /// escribe `tools/wan22/wan22_sensibilidad.py` del motor. Sin ella, HQ44, HQ52 y HQ31 se cuantizan sin calibrar.
    pub importance: Option<&'a Path>,
    /// Para pruebas: solo los primeros bloques de cada DiT.
    pub max_blocks: Option<usize>,
}

/// El escalón de cada grupo. `text`: embedding y lineales del codificador; `high` y `low`: las
/// lineales de los bloques de cada DiT; `io`: las de fuera (`text_in`, `proj_out`). El VAE, las
/// normas, los sesgos, las tablas y `patch_in` (64 columnas) van siempre en FP16.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Levels { pub text: &'static str, pub high: &'static str, pub low: &'static str, pub io: &'static str, pub rules: Vec<Rule> }

/// `high.self.v.0-4=hq52`: un tipo de matriz de un DiT (o de los dos, `dit.`), en todos sus bloques o en
/// los del tramo. Se miran en orden y manda la última que toca.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rule { pub spec: String, dit: Option<&'static str>, part: &'static str, blocks: (usize, usize), level: &'static str }

/// Las matrices de un bloque, con el nombre del HNF.
const PARTS: [&str; 10] = ["self.q", "self.k", "self.v", "self.o", "cross.q", "cross.k", "cross.v", "cross.o", "mlp_up", "mlp_down"];

impl Rule {
    fn parse(group: &str, level: &'static str) -> Option<Self> {
        let (dit, rest) = group.split_once('.')?;
        let dit = match dit { "high" => Some("dit_high."), "low" => Some("dit_low."), "dit" => None, _ => return None };
        let part = PARTS.into_iter().find(|p| rest == *p || rest.strip_prefix(p).map_or(false, |r| r.starts_with('.')))?;
        let blocks = match rest[part.len()..].strip_prefix('.') {
            None => (0, usize::MAX),
            Some(range) => {
                let (a, b) = range.split_once('-').unwrap_or((range, range));
                (a.parse().ok()?, b.parse().ok()?)
            }
        };
        (blocks.0 <= blocks.1).then(|| Rule { spec: format!("{group}={level}"), dit, part, blocks, level })
    }

    fn matches(&self, canonical: &str) -> bool {
        let Some((dit, rest)) = canonical.split_once("block") else { return false };
        let Some((block, part)) = rest.strip_suffix(".weight").and_then(|r| r.split_once('.')) else { return false };
        dit.starts_with("dit_") && self.dit.map_or(true, |d| d == dit) && part == self.part
            && block.parse::<usize>().map_or(false, |b| (self.blocks.0..=self.blocks.1).contains(&b))
    }
}

impl Levels {
    pub fn fp16() -> Self { Levels { text: "fp16", high: "fp16", low: "fp16", io: "fp16", rules: Vec::new() } }

    /// `grupo=escalón` separados por comas, sobre FP16. Grupos: `text`, `high`, `low`, `dit` (los dos), `io` y
    /// `todo`, y dentro de los DiT las reglas de `Rule`.
    pub fn parse(spec: &str) -> Result<Self> {
        let mut levels = Levels::fp16();
        for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (group, level) = part.split_once('=').with_context(|| format!("«{part}»: se espera grupo=escalón"))?;
            let level = match crate::metadata::canonical_dtype(level).as_str() {
                "fp16" => "fp16", "hq8" => "hq8", "hq52" => "hq52", "hq44" => crate::hqs::v4::DTYPE,
                "hq31_g16" => crate::hqs::g16::DTYPE,
                other => bail!("escalón desconocido: {other} (fp16, hq8, hq52, hq44 o hq31_g16)"),
            };
            match group {
                "text" => levels.text = level, "high" => levels.high = level, "low" => levels.low = level,
                "dit" => { levels.high = level; levels.low = level }
                "io" => levels.io = level,
                "todo" => levels = Levels { text: level, high: level, low: level, io: level, rules: levels.rules },
                other => levels.rules.push(Rule::parse(other, level).with_context(||
                    format!("grupo desconocido: {other} (text, high, low, dit, io, todo o, por ejemplo, high.self.v.0-4)"))?),
            }
        }
        Ok(levels)
    }

    pub fn describe(&self) -> String {
        self.rules.iter().fold(format!("text={},high={},low={},io={}", self.text, self.high, self.low, self.io), |s, r| s + "," + &r.spec)
    }

    fn of(&self, canonical: &str, shape: &[usize]) -> Result<&'static str> {
        let matrix = shape.len() == 2 && canonical.ends_with(".weight") && !canonical.contains("norm");
        let level = if !matrix || canonical.starts_with("vae.") || canonical.ends_with(".patch_in.weight") || canonical.ends_with(".attn.rel_bias.weight") {
            "fp16"
        } else if let Some(rule) = self.rules.iter().rev().find(|r| r.matches(canonical)) {
            rule.level
        } else if canonical.starts_with("text.") {
            self.text
        } else if canonical.starts_with("dit_high.block") {
            self.high
        } else if canonical.starts_with("dit_low.block") {
            self.low
        } else {
            self.io
        };
        ensure!(level == "fp16" || shape[1] % 256 == 0, "{canonical}: {level} pide filas de un múltiplo de 256 y tiene {shape:?}");
        Ok(level)
    }
}

/// Nombre canónico de un tensor de UMT5 y su capa.
pub fn map_text(name: &str) -> Option<(String, i32)> {
    match name {
        "shared.weight" => return Some(("text.token_embedding.weight".into(), -1)),
        "encoder.final_layer_norm.weight" => return Some(("text.final_norm.weight".into(), -1)),
        _ => {}
    }
    let (index, part) = name.strip_prefix("encoder.block.")?.split_once('.')?;
    let layer: usize = index.parse().ok()?;
    let part = match part {
        "layer.0.layer_norm.weight" => "ln_attn_in.weight",
        "layer.0.SelfAttention.q.weight" => "attn.q_proj.weight",
        "layer.0.SelfAttention.k.weight" => "attn.k_proj.weight",
        "layer.0.SelfAttention.v.weight" => "attn.v_proj.weight",
        "layer.0.SelfAttention.o.weight" => "attn.o_proj.weight",
        "layer.0.SelfAttention.relative_attention_bias.weight" => "attn.rel_bias.weight",
        "layer.1.layer_norm.weight" => "ln_attn_out.weight",
        // wo(gelu(wi_0·x) · wi_1·x)
        "layer.1.DenseReluDense.wi_0.weight" => "mlp.gate.weight",
        "layer.1.DenseReluDense.wi_1.weight" => "mlp.up.weight",
        "layer.1.DenseReluDense.wo.weight" => "mlp.down.weight",
        _ => return None,
    };
    Some((format!("text.layer{layer}.{part}"), layer as i32))
}

/// Lo del DiT que solo sirve para calcular las tablas de modulación.
fn is_modulation(name: &str) -> bool {
    name.ends_with("scale_shift_table") || name.starts_with("condition_embedder.time_")
}

/// Nombre canónico (sin el prefijo del DiT) de un tensor suyo y su bloque.
pub fn map_dit(name: &str) -> Option<(String, i32)> {
    let (module, kind) = name.rsplit_once('.')?;
    let global = match module {
        "patch_embedding" => Some("patch_in"),
        "condition_embedder.text_embedder.linear_1" => Some("text_in1"),
        "condition_embedder.text_embedder.linear_2" => Some("text_in2"),
        "proj_out" => Some("proj_out"),
        _ => None,
    };
    if let Some(g) = global { return Some((format!("{g}.{kind}"), -1)); }
    let (index, module) = module.strip_prefix("blocks.")?.split_once('.')?;
    let block: usize = index.parse().ok()?;
    let part = match module {
        "attn1.to_q" => "self.q", "attn1.to_k" => "self.k", "attn1.to_v" => "self.v", "attn1.to_out.0" => "self.o",
        "attn1.norm_q" => "self.q_norm", "attn1.norm_k" => "self.k_norm",
        "attn2.to_q" => "cross.q", "attn2.to_k" => "cross.k", "attn2.to_v" => "cross.v", "attn2.to_out.0" => "cross.o",
        "attn2.norm_q" => "cross.q_norm", "attn2.norm_k" => "cross.k_norm",
        "norm2" => "cross_norm",
        "ffn.net.0.proj" => "mlp_up", "ffn.net.2" => "mlp_down",
        _ => return None,
    };
    Some((format!("block{block}.{part}.{kind}"), block as i32))
}

pub fn expected_text(layers: usize) -> usize { 2 + 10 * layers }
/// Por bloque: ocho lineales de atención y dos de la MLP con su sesgo, cuatro normas de q y k, la
/// norma con peso y sesgo de la atención cruzada y la tabla. Fuera: cuatro lineales con sesgo y la tabla.
pub fn expected_dit(blocks: usize) -> usize { 9 + 27 * blocks }

/// Los sigmas con el desplazamiento: `s·x / (1 + (s − 1)·x)` sobre 1, 3/4, 1/2 y 1/4. El 0 final no es un paso.
pub fn sigmas() -> Vec<f32> {
    (0..STEPS).map(|i| { let x = 1.0 - i as f64 / STEPS as f64; (SHIFT * x / (1.0 + (SHIFT - 1.0) * x)) as f32 }).collect()
}

/// El embebido sinusoidal de diffusers (`Timesteps(256, flip_sin_to_cos=True)`) del paso `sigma · 1000`.
pub fn timestep_embedding(t: f32) -> Vec<f32> {
    let half = 128;
    let args: Vec<f32> = (0..half).map(|i| t * (-(10000f32.ln()) * i as f32 / half as f32).exp()).collect();
    args.iter().map(|a| a.cos()).chain(args.iter().map(|a| a.sin())).collect()
}

/// `W·x + b` en FP32, como diffusers deja el embebido del tiempo.
fn linear(reader: &SafetensorReader, lora: &SafetensorReader, prefix: &str, x: &[f32]) -> Result<Vec<f32>> {
    let name = format!("{prefix}.weight");
    let shape = &reader.tensor_info(&name).with_context(|| format!("falta {name}"))?.shape;
    ensure!(shape.len() == 2 && shape[1] == x.len(), "{name}: forma {shape:?} y entrada {}", x.len());
    let w = wan22_lora::read(reader, lora, &name)?;
    let bias = wan22_lora::read(reader, lora, &format!("{prefix}.bias"))?;
    Ok(w.par_chunks(x.len()).zip(&bias).map(|(row, b)| {
        row.iter().zip(x).map(|(&w, &x)| w as f64 * x as f64).sum::<f64>() as f32 + b
    }).collect())
}

type Table = (String, i32, Vec<usize>, Vec<u8>);

/// Las tablas de modulación de un DiT, una fila por cada uno de sus pasos.
fn modulation_tables(reader: &SafetensorReader, lora: &SafetensorReader, blocks: usize, sigmas: &[f32], inexact: &mut u64) -> Result<Vec<Table>> {
    let (mut temb, mut projected) = (Vec::new(), Vec::new());
    for &sigma in sigmas {
        let hidden = linear(reader, lora, "condition_embedder.time_embedder.linear_1", &timestep_embedding(sigma * 1000.0))?;
        let e = linear(reader, lora, "condition_embedder.time_embedder.linear_2", &hidden.into_iter().map(silu).collect::<Vec<_>>())?;
        projected.push(linear(reader, lora, "condition_embedder.time_proj", &e.iter().map(|&v| silu(v)).collect::<Vec<_>>())?);
        temb.push(e);
    }
    let dim = temb[0].len();
    ensure!(projected[0].len() == 6 * dim, "time_proj da {} valores y se esperaban {}", projected[0].len(), 6 * dim);
    let mut pack = |what: &str, rows: Vec<Vec<f32>>| -> Result<(Vec<usize>, Vec<u8>)> {
        let shape = vec![rows.len(), rows[0].len()];
        let mut bytes = Vec::new();
        for v in rows.into_iter().flatten() {
            let h = f16::from_f32(v);
            ensure!(h.is_finite(), "{what}: {v} se sale de FP16");
            if h.to_f32() != v { *inexact += 1; }
            bytes.extend_from_slice(&h.to_le_bytes());
        }
        Ok((shape, bytes))
    };
    let mut out = Vec::new();
    for i in 0..blocks {
        let table = wan22_lora::read(reader, lora, &format!("blocks.{i}.scale_shift_table"))?;
        ensure!(table.len() == 6 * dim, "blocks.{i}.scale_shift_table: {} valores", table.len());
        let (shape, bytes) = pack("modulación", projected.iter().map(|p| p.iter().zip(&table).map(|(a, b)| a + b).collect()).collect())?;
        out.push((format!("block{i}.mod"), i as i32, shape, bytes));
    }
    // diffusers la guarda (shift, scale); aquí (scale, shift), como en el 2512.
    let table = wan22_lora::read(reader, lora, "scale_shift_table")?;
    ensure!(table.len() == 2 * dim, "scale_shift_table: {} valores", table.len());
    let (shape, bytes) = pack("norm_out", temb.iter().map(|e| {
        (0..2 * dim).map(|j| e[j % dim] + table[(j + dim) % (2 * dim)]).collect()
    }).collect())?;
    out.push(("norm_out.mod".into(), -1, shape, bytes));
    Ok(out)
}

/// De dónde salen los bytes de cada tensor planeado.
enum Origin<'a> {
    Source(&'a SafetensorReader),
    /// Con lo que la LoRA le suma.
    Fused(&'a SafetensorReader, &'a SafetensorReader),
    /// Calculado aquí, ya en FP16.
    Table(Vec<u8>),
    /// Un núcleo causal 3D con el tiempo por fuera de los canales de entrada.
    TimeFirst(&'a SafetensorReader),
}

/// `[salida, entrada, t, kh, kw]` → `[salida, t, entrada, kh, kw]`, en bytes de origen.
fn time_first(raw: &[u8], shape: &[usize], width: usize) -> Vec<u8> {
    let (outs, ins, t, plane) = (shape[0], shape[1], shape[2], shape[3] * shape[4] * width);
    let mut out = Vec::with_capacity(raw.len());
    for o in 0..outs { for k in 0..t { for i in 0..ins {
        let at = ((o * ins + i) * t + k) * plane;
        out.extend_from_slice(&raw[at..at + plane]);
    } } }
    out
}

/// La importancia de una matriz de un DiT que va en un formato calibrado; vacía para lo demás.
fn importance_for(dir: Option<&Path>, t: &Planned) -> Result<Vec<f32>> {
    let Some(dir) = dir else { return Ok(Vec::new()) };
    if !(t.canonical.starts_with("dit_") && t.canonical.contains(".block")) || t.dtype == "fp16" || t.dtype == "hq8" { return Ok(Vec::new()); }
    let path = dir.join(format!("{}.f32", t.canonical));
    let bytes = std::fs::read(&path).with_context(|| format!("falta la importancia {}", path.display()))?;
    ensure!(bytes.len() == t.shape[1] * 4, "{}: la importancia trae {} bytes y se esperan {}", t.canonical, bytes.len(), t.shape[1] * 4);
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

type Payload = (u64, u64, Vec<u64>, Vec<([u8; 16], u64)>);

/// Espera mientras `marker` exista: el fichero que se va a leer aún se está rellenando.
fn wait_for(marker: &Path) {
    if marker.exists() { println!("esperando a que desaparezca {}", marker.display()); }
    while marker.exists() { std::thread::sleep(std::time::Duration::from_secs(1)); }
}

/// `pending`: el prefijo de unos tensores y la marca que hay que esperar antes de leer el primero.
fn write_payload(builder: &mut Builder, entries: &[(Planned, Origin)], importance: Option<&Path>, pending: Option<(&str, &Path)>,
                 inexact: &mut u64) -> Result<Payload> {
    let mut layout = Vec::with_capacity(entries.len());
    let mut end = 0u64;
    for (t, _) in entries { let at = align_up(end, TENSOR_ALIGN); layout.push(at); end = at + t.bytes; }
    let mut hashes = Vec::with_capacity(entries.len());
    let (at, _) = builder.payload(end, 4096, |w| {
        let mut written = 0u64;
        for ((t, origin), &at) in entries.iter().zip(&layout) {
            w.write_all(&vec![0u8; (at - written) as usize])?;
            if let Some((prefix, marker)) = pending { if t.canonical.starts_with(prefix) { wait_for(marker); } }
            let mut hashing = Hashing { inner: &mut *w, state: xxhash_rust::xxh3::Xxh3::new(), written: 0 };
            let source_hash = match origin {
                Origin::Source(reader) => {
                    let raw = reader.read_raw(&t.source)?;
                    *inexact += emit(&mut hashing, t, raw, &reader.tensor_info(&t.source).unwrap().dtype, &[])?;
                    xxhash_rust::xxh3::xxh3_64(raw)
                }
                Origin::Fused(reader, lora) => {
                    let raw: Vec<u8> = wan22_lora::read(reader, lora, &t.source)?.iter().flat_map(|v| v.to_le_bytes()).collect();
                    emit(&mut hashing, t, &raw, "F32", &importance_for(importance, t)?)?;
                    xxhash_rust::xxh3::xxh3_64(reader.read_raw(&t.source)?)
                }
                Origin::TimeFirst(reader) => {
                    let raw = reader.read_raw(&t.source)?;
                    let info = reader.tensor_info(&t.source).unwrap();
                    let width = if info.dtype == "F32" { 4 } else { 2 };
                    *inexact += emit(&mut hashing, t, &time_first(raw, &info.shape, width), &info.dtype, &[])?;
                    xxhash_rust::xxh3::xxh3_64(raw)
                }
                Origin::Table(bytes) => {
                    emit(&mut hashing, t, bytes, "F16", &[])?;
                    xxhash_rust::xxh3::xxh3_64(bytes)
                }
            };
            ensure!(hashing.written == t.bytes, "{}: {} bytes escritos, {} previstos", t.canonical, hashing.written, t.bytes);
            hashes.push((hashing.state.digest128().to_le_bytes(), source_hash));
            written = at + t.bytes;
        }
        Ok(())
    })?;
    Ok((at, end, layout, hashes))
}

/// La configuración TNIH del texto. No tiene campos para lo propio de T5 (codificador bidireccional
/// con sesgo de posición relativa por capa): eso va en las propiedades `umt5_*`.
fn text_hints(text: &serde_json::Value) -> Result<serde_json::Value> {
    let field = |key: &str| text[key].as_u64().with_context(|| format!("falta {key}"));
    Ok(json!({
        "arch": "umt5_encoder", "dtype": "fp16",
        "num_hidden_layers": field("num_layers")?, "hidden_size": field("d_model")?,
        "intermediate_size": field("d_ff")?, "vocab_size": field("vocab_size")?,
        "num_attention_heads": field("num_heads")?, "num_key_value_heads": field("num_heads")?,
        "head_dim": field("d_kv")?, "attention_type": "gqa", "attention_bias": false,
        "qkv_layout": "separate", "use_qk_norm": false, "parallel_attention": false, "kv_layout": "BHSD",
        "mlp_type": "swiglu", "mlp_activation": "gelu", "mlp_bias": false,
        "norm_type": "rmsnorm", "norm_bias": false, "rms_norm_eps": text["layer_norm_epsilon"].as_f64().context("falta layer_norm_epsilon")?,
        "pre_norm": true, "final_norm": true, "rope_type": "none", "rope_dim": 0,
        "tie_word_embeddings": false, "embedding_bias": false, "lm_head_bias": false,
        "max_position_embeddings": 512, "moe_enabled": false,
        "supports_flash_attention": false, "supports_paged_attention": false, "supports_sdpa": false
    }))
}

/// Solo el tokenizer, para comprobarlo sin convertir el modelo entero.
pub fn tokenizer_htf(model: &Path) -> Result<Vec<u8>> { crate::htf::build_htf(model.join("tokenizer")) }

/// ¿Es Wan 2.2 A14B, de texto o de imagen a vídeo, en formato diffusers?
pub fn is_wan22(model: &Path) -> bool {
    read_json(&model.join("model_index.json")).map_or(false, |m| m["_class_name"] == "WanPipeline" || m["_class_name"] == IMAGE_PIPELINE)
}

fn find_lora(folder: &Path, class: &str) -> Result<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(folder).with_context(|| format!("no leo {}", folder.display()))?
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| p.extension().map_or(false, |e| e == "safetensors") && p.file_name().map_or(false, |n| n.to_string_lossy().contains(class)))
        .collect();
    ensure!(found.len() == 1, "{}: se espera una LoRA *{class}*.safetensors y hay {}", folder.display(), found.len());
    Ok(found.remove(0))
}

pub fn convert(o: &Options) -> Result<[u8; 16]> {
    ensure!(!o.out.exists(), "{} ya existe", o.out.display());
    let index = read_json(&o.model.join("model_index.json"))?;
    ensure!(is_wan22(o.model) && index["transformer_2"][0].is_string(),
        "requiere Wan 2.2 A14B, T2V o I2V, con transformer y transformer_2 (el 5B no se convierte)");
    let from_image = index["_class_name"] == IMAGE_PIPELINE;
    let text = read_json(&o.model.join("text_encoder/config.json"))?;
    ensure!(text["model_type"] == "umt5" && text["dense_act_fn"] == "gelu_new" && text["is_gated_act"] == true,
        "el codificador de Wan que se conoce es UMT5 con gated-gelu");
    let dit = read_json(&o.model.join("transformer/config.json"))?;
    let dit_low = read_json(&o.model.join("transformer_2/config.json"))?;
    for d in [&dit, &dit_low] {
        ensure!(d["_class_name"] == "WanTransformer3DModel" && d["patch_size"] == json!([1, 2, 2]) && d["image_dim"].is_null()
            && d["added_kv_proj_dim"].is_null() && d["qk_norm"] == "rms_norm_across_heads" && d["cross_attn_norm"] == true
            && d["in_channels"].as_u64() == d["out_channels"].as_u64().map(|c| if from_image { 2 * c + 4 } else { c }), "un DiT de Wan con opciones que esta conversión no conoce");
    }
    for key in ["num_layers", "num_attention_heads", "attention_head_dim", "ffn_dim", "in_channels", "out_channels", "text_dim", "freq_dim"] {
        ensure!(dit[key] == dit_low[key], "los dos DiT tienen {key} distinto");
    }
    ensure!(dit["freq_dim"] == 256, "freq_dim distinto de 256");
    let vae = read_json(&o.model.join("vae/config.json"))?;
    ensure!(vae["_class_name"] == "AutoencoderKLWan" && vae["is_residual"].as_bool() != Some(true)
        && vae["attn_scales"].as_array().map_or(false, |a| a.is_empty()), "el VAE que se conoce es el de Wan 2.1");
    let layers = text["num_layers"].as_u64().context("falta num_layers")? as usize;
    let all_blocks = dit["num_layers"].as_u64().context("falta num_layers")? as usize;
    let blocks = o.max_blocks.map_or(all_blocks, |n| n.min(all_blocks));
    ensure!(blocks >= 1, "--bloques: al menos 1");
    let dropped = |name: &str| name.strip_prefix("blocks.").and_then(|r| r.split('.').next())
        .and_then(|i| i.parse::<usize>().ok()).map_or(false, |i| i >= blocks);
    let check_dtype = |name: &str, dtype: &str| -> Result<()> {
        ensure!(["BF16", "F16", "F32"].contains(&dtype), "{name}: dtype {dtype} no admitido"); Ok(())
    };

    let text_reader = SafetensorReader::from_folder(o.model.join("text_encoder"))?;
    let vae_reader = SafetensorReader::from_folder(o.model.join("vae"))?;
    let mut dit_readers = Vec::new();
    for (folder, prefix, class) in EXPERTS {
        let path = find_lora(o.lora, class)?;
        dit_readers.push((prefix, SafetensorReader::from_folder(o.model.join(folder))?, SafetensorReader::from_file(&path)?, path));
    }

    let mut text_entries = Vec::new();
    for (name, info) in text_reader.iter_tensors() {
        // Algunas exportaciones repiten el embedding con otro nombre.
        if name == "encoder.embed_tokens.weight" { continue; }
        check_dtype(name, &info.dtype)?;
        let (canonical, layer) = map_text(name).with_context(|| format!("{name}: tensor del codificador que esta conversión no conoce"))?;
        let dtype = o.levels.of(&canonical, &info.shape)?;
        text_entries.push((planned(canonical, name, layer, info.shape.clone(), dtype), Origin::Source(&text_reader)));
    }
    let sigmas = sigmas();
    let mut inexact = 0u64;
    let mut dit_entries = Vec::new();
    let mut lora_used = 0usize;
    for (e, (prefix, reader, lora, _)) in dit_readers.iter().enumerate() {
        let before = dit_entries.len();
        let (mut used, mut names) = (0usize, Vec::new());
        for (name, info) in reader.iter_tensors() {
            check_dtype(name, &info.dtype)?;
            if dropped(name) { continue; }
            names.push(name);
            if is_modulation(name) { continue; }
            let (canonical, layer) = map_dit(name).with_context(|| format!("{name}: tensor del DiT que esta conversión no conoce"))?;
            let canonical = format!("{prefix}.{canonical}");
            // Los parches [dim, canales, 1, 2, 2] son una lineal sobre los canales de cada parche.
            let shape = if info.shape.len() == 5 { vec![info.shape[0], info.shape[1..].iter().product()] } else { info.shape.clone() };
            let dtype = o.levels.of(&canonical, &shape)?;
            let parts = wan22_lora::parts(lora, name);
            if name.starts_with("blocks.") && parts.iter().any(|p| p.ends_with(".lora_down.weight")) { used += 1; }
            let origin = if parts.is_empty() { Origin::Source(reader) } else { Origin::Fused(reader, lora) };
            dit_entries.push((planned(canonical, name, layer, shape, dtype), origin));
        }
        let left = wan22_lora::unused(lora, &names, dropped);
        ensure!(left.is_empty(), "{prefix}: la LoRA trae {} tensores que no se saben aplicar, como {}", left.len(), left[0]);
        ensure!(used == 10 * blocks, "{prefix}: la LoRA toca {used} matrices de los bloques y se esperaban {}", 10 * blocks);
        lora_used += used;
        let own = &sigmas[e * STEPS_PER_EXPERT..(e + 1) * STEPS_PER_EXPERT];
        for (canonical, layer, shape, bytes) in modulation_tables(reader, lora, blocks, own, &mut inexact)? {
            dit_entries.push((planned(format!("{prefix}.{canonical}"), "", layer, shape, "fp16"), Origin::Table(bytes)));
        }
        let count = dit_entries.len() - before;
        ensure!(count == expected_dit(blocks), "{prefix}: {count} tensores y se esperaban {}", expected_dit(blocks));
    }
    // El codificador del VAE solo hace falta para partir de una foto.
    let mut vae_entries = Vec::new();
    for (name, info) in vae_reader.iter_tensors() {
        check_dtype(name, &info.dtype)?;
        if !from_image && (name.starts_with("encoder.") || name.starts_with("quant_conv.")) { continue; }
        let s = &info.shape;
        let canonical = format!("vae.{name}");
        vae_entries.push(if s.len() == 5 {
            (planned(canonical, name, -1, vec![s[0], s[2] * s[1], s[3], s[4]], "fp16"), Origin::TimeFirst(&vae_reader))
        } else {
            (planned(canonical, name, -1, s.clone(), "fp16"), Origin::Source(&vae_reader))
        });
    }
    ensure!(text_entries.len() == expected_text(layers), "{} tensores del texto y se esperaban {}", text_entries.len(), expected_text(layers));
    ensure!(vae_entries.iter().any(|t| t.0.canonical.starts_with("vae.decoder.")), "el VAE no trae decodificador");
    ensure!(!from_image || vae_entries.iter().any(|t| t.0.canonical.starts_with("vae.encoder.")), "el VAE no trae codificador");
    text_entries.sort_by(|a, b| (a.0.layer, &a.0.canonical).cmp(&(b.0.layer, &b.0.canonical)));
    // Un DiT detrás de otro, y cada uno por bloques: así se leen y se sueltan por separado.
    dit_entries.sort_by_cached_key(|t| (t.0.canonical.starts_with("dit_low."), t.0.layer, t.0.canonical.clone()));
    vae_entries.sort_by(|a, b| a.0.canonical.cmp(&b.0.canonical));

    let config = build_execution_hints_binary(&text_hints(&text)?)?;
    let tokenizer = tokenizer_htf(o.model)?;
    ensure!(tokenizer.len() > 64, "falta el tokenizer");
    let base_id = crate::base_id::compute(&o.model.join("transformer"))?;

    let mut builder = Builder::create(o.out)?;
    let text_payload = write_payload(&mut builder, &text_entries, o.importance, None, &mut inexact)?;
    let (tok_at, tok_hash) = builder.payload(tokenizer.len() as u64, 4096, |w| { w.write_all(&tokenizer)?; Ok(()) })?;
    let (cfg_at, cfg_hash) = builder.payload(config.len() as u64, 4096, |w| { w.write_all(&config)?; Ok(()) })?;
    let marker = o.model.join(EXPERTS[1].0).join("PENDIENTE");
    let dit_payload = write_payload(&mut builder, &dit_entries, o.importance, Some((EXPERTS[1].1, &marker)), &mut inexact)?;
    let vae_payload = write_payload(&mut builder, &vae_entries, o.importance, None, &mut inexact)?;

    let mut md = Metadata::default();
    let add = |md: &mut Metadata, id: u32, kind: u32, name: &str, depends_on: Option<u32>, entries: &[(Planned, Origin)],
                   (at, size, layout, hashes): &Payload| {
        let first = md.tensors.len() as u32;
        for (i, (t, _)) in entries.iter().enumerate() {
            md.tensors.push(Tensor { name: t.canonical.clone(), component: id, layer: t.layer, dtype: t.dtype.into(),
                shape: t.shape.iter().map(|&d| d as u64).collect(), logical_last: *t.shape.last().unwrap_or(&1) as u64,
                offset: at + layout[i], size: t.bytes, experts: 0, hash: hashes[i].0, source: t.source.clone(),
                source_hash: hashes[i].1 });
        }
        md.components.push(Component { id, kind, required: true, name: name.into(), payload_offset: *at,
            payload_size: *size, alignment: 4096, weight_bytes: entries.iter().map(|t| t.0.bytes).sum(), memory: None,
            first_tensor: first, tensor_count: entries.len() as u32, depends_on, composite: [0; 16], bytes_hash: [0; 16] });
    };
    add(&mut md, 1, kind::TEXT, "codificador UMT5-XXL", None, &text_entries, &text_payload);
    let n = md.tensors.len() as u32;
    let blob = |id, kind, name: &str, offset, size: usize, hash| Component {
        id, kind, required: true, name: name.into(), payload_offset: offset, payload_size: size as u64, alignment: 4096,
        weight_bytes: 0, memory: None, first_tensor: n, tensor_count: 0, depends_on: None, composite: [0; 16], bytes_hash: hash };
    md.components.push(blob(2, kind::TOKENIZER, "tokenizer HTF3 (Unigram)", tok_at, tokenizer.len(), tok_hash));
    md.components.push(blob(3, kind::CONFIG, "configuración TNIH", cfg_at, config.len(), cfg_hash));
    add(&mut md, 5, kind::DIFFUSION, "difusión Wan 2.2 A14B (mucho y poco ruido, 4 pasos)", Some(1), &dit_entries, &dit_payload);
    add(&mut md, 6, kind::AUTOENCODER, if from_image { "VAE de Wan 2.1" } else { "decodificador del VAE de Wan 2.1" }, None, &vae_entries, &vae_payload);

    let int = |from: &serde_json::Value, key: &str| -> Result<Value> {
        Ok(Value::Int(from[key].as_i64().with_context(|| format!("falta {key}"))?))
    };
    let listed = |from: &serde_json::Value, key: &str| -> Result<Value> {
        let values = from[key].as_array().with_context(|| format!("falta {key}"))?;
        Ok(Value::Str(values.iter().map(|v| match v.as_bool() {
            Some(b) => Ok(if b { "1".to_string() } else { "0".to_string() }),
            None => v.as_f64().map(|x| x.to_string()).with_context(|| key.to_string()),
        }).collect::<Result<Vec<_>>>()?.join(",")))
    };
    // El reparto de la cabeza en ejes de WanRotaryPosEmbed: alto y ancho, 2·(dim/6); el tiempo, el resto.
    let head_dim = dit["attention_head_dim"].as_u64().context("falta attention_head_dim")?;
    let side = 2 * (head_dim / 6);
    let properties: Vec<(&str, Value)> = vec![
        ("video_family", Value::Str("wan22".into())),
        ("video_prompt_max_tokens", Value::Int(512)),
        // Cuántos cuadros por segundo espera el modelo y el tamaño por defecto (cuadros: 4n + 1).
        ("video_fps", Value::Int(16)),
        ("video_default_frames", Value::Int(81)),
        ("video_default_width", Value::Int(832)),
        ("video_default_height", Value::Int(480)),
        ("video_size_multiple", Value::Int(16)),
        // Los pasos de las LoRA. Cada DiT hace `video_steps_per_expert`, en este orden, y sus tablas
        // `*.mod` traen una fila por cada paso suyo.
        ("video_sigmas", Value::Str(sigmas.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(","))),
        ("video_experts", Value::Str(EXPERTS.map(|e| e.1).join(","))),
        ("video_steps_per_expert", Value::Int(STEPS_PER_EXPERT as i64)),
        ("umt5_relative_buckets", int(&text, "relative_attention_num_buckets")?),
        ("umt5_relative_max_distance", int(&text, "relative_attention_max_distance")?),
        ("dit_layers", Value::Int(blocks as i64)),
        ("dit_heads", int(&dit, "num_attention_heads")?),
        ("dit_head_dim", Value::Int(head_dim as i64)),
        ("dit_mlp_hidden", int(&dit, "ffn_dim")?),
        // En T2V son iguales; en I2V, los de más son la máscara y los latentes de la foto.
        ("dit_in_channels", int(&dit, "in_channels")?),
        ("dit_out_channels", int(&dit, "out_channels")?),
        ("dit_patch", Value::Int(2)),
        ("dit_context_dim", int(&dit, "text_dim")?),
        ("dit_rope_axes", Value::Str(format!("{},{side},{side}", head_dim - 2 * side))),
        ("dit_rope_theta", Value::Real(10000.0)),
        ("dit_norm_eps", Value::Real(dit["eps"].as_f64().context("falta eps")?)),
        ("vae_latent_channels", int(&vae, "z_dim")?),
        ("vae_base_dim", int(&vae, "base_dim")?),
        ("vae_dim_mult", listed(&vae, "dim_mult")?),
        ("vae_res_blocks", int(&vae, "num_res_blocks")?),
        ("vae_temporal_downsample", listed(&vae, "temperal_downsample")?),
        ("vae_scale", Value::Int(8)),
        ("vae_scale_temporal", Value::Int(4)),
        ("vae_latents_mean", listed(&vae, "latents_mean")?),
        ("vae_latents_std", listed(&vae, "latents_std")?),
    ];
    for (key, value) in properties {
        md.properties.push((3, Property { key: key.into(), value }));
    }
    for i in 0..md.components.len() { md.components[i].composite = md.composite(&md.components[i]); }

    // Solo el nombre de cada carpeta: el fichero se publica y la ruta es de este equipo.
    let folder = |d: &Path| d.file_name().unwrap_or_default().to_string_lossy().to_string();
    let identity = md.identity();
    let loras = dit_readers.iter().map(|d| d.3.file_name().unwrap_or_default().to_string_lossy().to_string()).collect::<Vec<_>>().join(",");
    md.provenance.push(Step { kind: step::CONVERT, state: step::COMPLETE, tool: "hnf10 convert".into(),
        version: env!("CARGO_PKG_VERSION").into(), commit: o.commit.into(), input: [0; 16], output: identity,
        calibration: String::new(), touched: vec![], params: vec![
            Property { key: "family".into(), value: Value::Str("wan22".into()) },
            Property { key: "profile".into(), value: Value::Str(o.levels.describe()) },
            Property { key: "calibration".into(), value: Value::Str(o.importance.map_or("none".into(), folder)) },
            Property { key: "lora".into(), value: Value::Str(loras) },
            Property { key: "lora_matrices".into(), value: Value::Int(lora_used as i64) },
            Property { key: "blocks".into(), value: Value::Str(format!("{blocks} de {all_blocks}")) },
            Property { key: "fp16_inexact_values".into(), value: Value::Int(inexact as i64) },
            Property { key: "base_id".into(), value: Value::Str(base_id) },
            Property { key: "source_model".into(), value: Value::Str(folder(o.model)) },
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
    fn names() {
        assert_eq!(map_text("shared.weight"), Some(("text.token_embedding.weight".into(), -1)));
        assert_eq!(map_text("encoder.block.23.layer.1.DenseReluDense.wo.weight"), Some(("text.layer23.mlp.down.weight".into(), 23)));
        assert_eq!(map_text("encoder.block.2.layer.0.SelfAttention.relative_attention_bias.weight"), Some(("text.layer2.attn.rel_bias.weight".into(), 2)));
        assert_eq!(map_dit("blocks.3.attn1.to_out.0.weight"), Some(("block3.self.o.weight".into(), 3)));
        assert_eq!(map_dit("blocks.39.norm2.bias"), Some(("block39.cross_norm.bias".into(), 39)));
        assert_eq!(map_dit("patch_embedding.weight"), Some(("patch_in.weight".into(), -1)));
        assert!(map_dit("blocks.3.scale_shift_table").is_none() && is_modulation("blocks.3.scale_shift_table"));
        assert!(is_modulation("scale_shift_table") && is_modulation("condition_embedder.time_proj.bias"));
        assert!(!is_modulation("condition_embedder.text_embedder.linear_1.weight"));
    }

    #[test]
    fn schedule_is_the_one_of_the_loras() {
        for (a, b) in sigmas().iter().zip([1.0, 0.9375, 0.833_333_3, 0.625]) { assert!((a - b).abs() < 1e-6, "{a} {b}"); }
    }

    #[test]
    fn causal_kernels_go_time_first() {
        // [1 salida, 2 entradas, t = 3, 1, 1] en bytes de 2: (i0: 0 1 2, i1: 3 4 5) → t0: 0 3, t1: 1 4, t2: 2 5.
        let raw: Vec<u8> = (0..6u8).flat_map(|v| [v, 0]).collect();
        assert_eq!(time_first(&raw, &[1, 2, 3, 1, 1], 2), vec![0, 0, 3, 0, 1, 0, 4, 0, 2, 0, 5, 0]);
    }

    #[test]
    fn levels_by_group() {
        let l = Levels::parse("todo=hq8,dit=hq44,low=hq52").unwrap();
        assert_eq!(l.of("dit_high.block0.self.q.weight", &[5120, 5120]).unwrap(), crate::hqs::v4::DTYPE);
        assert_eq!(l.of("dit_low.block0.mlp_up.weight", &[13824, 5120]).unwrap(), "hq52");
        assert_eq!(l.of("dit_low.text_in1.weight", &[5120, 4096]).unwrap(), "hq8");
        assert_eq!(l.of("dit_low.patch_in.weight", &[5120, 64]).unwrap(), "fp16");
        assert_eq!(l.of("dit_low.block0.mod", &[2, 30720]).unwrap(), "fp16");
        assert_eq!(l.of("text.layer0.attn.rel_bias.weight", &[32, 64]).unwrap(), "fp16");
        assert!(Levels::parse("dit=hq3").is_err());
        // Dentro de un DiT: por tipo de matriz y tramo de bloques, y la última regla manda.
        let l = Levels::parse("dit=hq44,dit.self.v=hq52,low.mlp_down.35-39=hq52,low.self.v.39=hq8").unwrap();
        let of = |name: &str| l.of(name, &[5120, 5120]).unwrap();
        assert_eq!((of("dit_high.block3.self.v.weight"), of("dit_low.block38.self.v.weight"), of("dit_low.block39.self.v.weight")), ("hq52", "hq52", "hq8"));
        assert_eq!((of("dit_low.block35.mlp_down.weight"), of("dit_high.block35.mlp_down.weight")), ("hq52", crate::hqs::v4::DTYPE));
        assert_eq!((of("dit_low.block3.mlp_down.weight"), of("dit_high.block3.cross.v.weight")), (crate::hqs::v4::DTYPE, crate::hqs::v4::DTYPE));
        assert!(Levels::parse("high.self.x=hq52").is_err() && Levels::parse("high.self.v.9-3=hq52").is_err() && Levels::parse("high.self.v2=hq52").is_err());
    }

    fn npy_f32(path: &Path) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap();
        let header = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        bytes[10 + header..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    /// Con el checkpoint y la referencia (`tools/wan22/wan22_ref.py` del motor, en FP32):
    /// `WAN22=<checkpoint> WAN22_REF=<carpeta> cargo test --release -- --ignored wan22`.
    #[test]
    #[ignore]
    fn tables_match_the_reference_modulation() {
        let model = PathBuf::from(std::env::var("WAN22").expect("WAN22"));
        let reference = PathBuf::from(std::env::var("WAN22_REF").expect("WAN22_REF"));
        for (e, (folder, _, _)) in EXPERTS.iter().enumerate() {
            let reader = SafetensorReader::from_folder(model.join(folder)).unwrap();
            let mut inexact = 0;
            let lora = SafetensorReader::from_file(find_lora(&model.join("lora-4pasos"), EXPERTS[e].2).unwrap()).unwrap();
            let tables = modulation_tables(&reader, &lora, 1, &sigmas()[2 * e..2 * e + 2], &mut inexact).unwrap();
            let block = wan22_lora::read(&reader, &lora, "blocks.0.scale_shift_table").unwrap();
            let last = wan22_lora::read(&reader, &lora, "scale_shift_table").unwrap();
            for row in 0..2 {
                let step = 2 * e + row;
                let (projected, temb) = (npy_f32(&reference.join(format!("step{step}_mod.npy"))), npy_f32(&reference.join(format!("step{step}_temb.npy"))));
                let dim = temb.len();
                let want = [projected.iter().zip(&block).map(|(a, b)| a + b).collect::<Vec<f32>>(),
                    (0..2 * dim).map(|j| temb[j % dim] + last[(j + dim) % (2 * dim)]).collect()];
                for (t, want) in tables.iter().zip(&want) {
                    let got: Vec<f32> = t.3.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect();
                    let got = &got[row * want.len()..(row + 1) * want.len()];
                    let num: f64 = got.iter().zip(want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
                    let den: f64 = want.iter().map(|&b| (b as f64).powi(2)).sum();
                    let rel = (num / den).sqrt();
                    println!("{folder} paso {step} {}: {:.5} %", t.0, 100.0 * rel);
                    assert!(rel < 1e-3);
                }
            }
        }
    }

    /// `WAN22=<checkpoint> WAN22_HTF=<salida> cargo test -- --ignored writes_the_unigram`: el HTF, para
    /// compararlo con el tokenizer de transformers desde el motor.
    #[test]
    #[ignore]
    fn writes_the_unigram_tokenizer() {
        let model = std::env::var("WAN22").expect("WAN22");
        std::fs::write(std::env::var("WAN22_HTF").expect("WAN22_HTF"), tokenizer_htf(Path::new(&model)).unwrap()).unwrap();
    }
}
