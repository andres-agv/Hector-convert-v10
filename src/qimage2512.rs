//! Conversión de Qwen-Image-2512 (diffusers, `QwenImagePipeline`) con su LoRA Lightning a HNFv10:
//! generación de imagen en pocos pasos fijos.
//!
//! | carpeta | componente | qué es |
//! |---|---|---|
//! | `text_encoder/` (Qwen2.5-VL, texto) | TEXT `text.*` | el codificador del prompt: las 28 capas y la norma final |
//! | `transformer/` (`QwenImageTransformer2DModel`) más la LoRA | DIFFUSION `dit.*` | el MMDiT de dos corrientes |
//! | `vae/` (`AutoencoderKLQwenImage`) | AUTOENCODER `vae.*` | codificador y decodificador de imagen |
//!
//! más el tokenizer (`tokenizer/`), la plantilla y la configuración TNIH del codificador. La torre
//! de visión del Qwen2.5-VL no va: generar desde texto no la usa.
//!
//! **La LoRA va fusionada** en las lineales que toca: `W + alpha/rango · up·down`.
//!
//! **La modulación va precalculada.** `img_mod`, `txt_mod` (cada bloque) y `norm_out.linear` solo
//! dependen del paso de tiempo, y con Lightning los pasos son fijos y no dependen del tamaño de la
//! imagen (`base_shift = max_shift = log 3`). En vez de esas matrices (un tercio del DiT) el HNF
//! guarda su salida para cada paso, calculada como la tubería de diffusers (el paso en BF16 y
//! dividido entre 1000; las lineales en BF16): `dit.blockN.{img,txt}.mod` `[pasos, 6·dim]` (shift1,
//! scale1, gate1, shift2, scale2, gate2) y `dit.norm_out.mod` `[pasos, 2·dim]` (scale, shift). El
//! embebido del tiempo, que solo servía para eso, tampoco va.
//!
//! **DiT.** Nombres en `map_dit`. El último bloque no trae `txt.o` ni `txt.mlp_*`: la salida de
//! texto del último bloque no la usa nadie.
//!
//! Lo que el motor necesita y no está en los tensores va en propiedades (`image_family` =
//! `qimage2512`), ver docs/HNFV10.md §22.
use crate::file::{open, verify_tensors, Builder};
use crate::format::align_up;
use crate::hints::binary::build_execution_hints_binary;
use crate::metadata::{kind, step, Component, Metadata, Property, Step, Tensor, Value};
use crate::qwen35::{emit, source_f32, stored_bytes, Change, Hashing, Planned, TENSOR_ALIGN};
use crate::SafetensorReader;
use anyhow::{bail, ensure, Context, Result};
use half::{bf16, f16};
use rayon::prelude::*;
use serde_json::json;
use std::path::Path;

/// La plantilla en crudo con la que el pipeline escribe el prompt (`prompt_template_encode`), y
/// cuántos de sus tokens del principio se quitan de la salida del codificador.
pub const PROMPT: &str = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, \
text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n";
pub const PROMPT_DROP: i64 = 34;

pub struct Options<'a> {
    pub model: &'a Path,
    pub out: &'a Path,
    pub commit: &'a str,
    pub levels: Levels,
    /// La LoRA Lightning (`Qwen-Image-2512-Lightning-*steps-*.safetensors`).
    pub lora: &'a Path,
    /// Los pasos para los que está destilada (8 o 4).
    pub steps: usize,
    /// Para pruebas: solo los primeros bloques del DiT (el último de ellos hace de último).
    pub max_blocks: Option<usize>,
}

/// El escalón de cada grupo. `text`: embedding y lineales del codificador; `dit`: las lineales de
/// los bloques; `io`: las de fuera (`txt_in`, `proj_out`). El VAE, las normas, los sesgos, las
/// tablas de modulación e `img_in` (64 columnas) van siempre en FP16.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Levels { pub text: &'static str, pub dit: &'static str, pub io: &'static str }

impl Levels {
    pub fn fp16() -> Self { Levels { text: "fp16", dit: "fp16", io: "fp16" } }

    /// `grupo=escalón` separados por comas, sobre FP16. Grupos: `text`, `dit`, `io` y `todo`.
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
                "text" => levels.text = level, "dit" => levels.dit = level, "io" => levels.io = level,
                "todo" => levels = Levels { text: level, dit: level, io: level },
                other => bail!("grupo desconocido: {other} (text, dit, io o todo)"),
            }
        }
        Ok(levels)
    }

    pub fn describe(&self) -> String { format!("text={},dit={},io={}", self.text, self.dit, self.io) }

    fn of(&self, canonical: &str, shape: &[usize]) -> Result<&'static str> {
        let matrix = shape.len() == 2 && canonical.ends_with(".weight") && !canonical.contains("norm");
        let level = if !matrix || canonical.starts_with("vae.") || canonical == "dit.img_in.weight" {
            "fp16"
        } else if canonical.starts_with("text.") {
            self.text
        } else if canonical.starts_with("dit.block") {
            self.dit
        } else {
            self.io
        };
        ensure!(level == "fp16" || shape[1] % 256 == 0, "{canonical}: {level} pide filas de un múltiplo de 256 y tiene {shape:?}");
        Ok(level)
    }
}

/// Nombre canónico de un tensor del codificador y su capa, o `None` si no es del texto.
pub fn map_text(name: &str) -> Option<(String, i32)> {
    match name {
        "model.embed_tokens.weight" => return Some(("text.token_embedding.weight".into(), -1)),
        "model.norm.weight" => return Some(("text.final_norm.weight".into(), -1)),
        _ => {}
    }
    let (index, part) = name.strip_prefix("model.layers.")?.split_once('.')?;
    let layer: usize = index.parse().ok()?;
    let part = match part {
        "input_layernorm.weight" => "ln_attn_in.weight",
        "post_attention_layernorm.weight" => "ln_attn_out.weight",
        "self_attn.q_proj.weight" => "attn.q_proj.weight", "self_attn.q_proj.bias" => "attn.q_proj.bias",
        "self_attn.k_proj.weight" => "attn.k_proj.weight", "self_attn.k_proj.bias" => "attn.k_proj.bias",
        "self_attn.v_proj.weight" => "attn.v_proj.weight", "self_attn.v_proj.bias" => "attn.v_proj.bias",
        "self_attn.o_proj.weight" => "attn.o_proj.weight",
        "mlp.gate_proj.weight" => "mlp.gate.weight",
        "mlp.up_proj.weight" => "mlp.up.weight",
        "mlp.down_proj.weight" => "mlp.down.weight",
        _ => return None,
    };
    Some((format!("text.layer{layer}.{part}"), layer as i32))
}

/// Lo del codificador que se deja fuera a propósito: la torre de visión y la cabeza.
fn text_skipped(name: &str) -> bool {
    name.starts_with("visual.") || name.starts_with("model.visual.") || name == "lm_head.weight"
}

/// Nombre canónico de un tensor del DiT y su bloque. `None` para lo que no se guarda tal cual: la
/// modulación y el embebido del tiempo (van en tablas, ver `is_modulation`) y la salida de texto del
/// último bloque (`last` es el índice del último bloque).
pub fn map_dit(name: &str, last: usize) -> Option<(String, i32)> {
    let global = |canonical: &str, kind: &str| Some((format!("dit.{canonical}.{kind}"), -1));
    if let Some((module, kind)) = name.rsplit_once('.') {
        match module {
            "img_in" => return global("img_in", kind),
            "txt_in" => return global("txt_in", kind),
            "txt_norm" => return global("txt_norm", kind),
            "proj_out" => return global("proj_out", kind),
            _ => {}
        }
    }
    let (index, rest) = name.strip_prefix("transformer_blocks.")?.split_once('.')?;
    let block: usize = index.parse().ok()?;
    let (module, kind) = rest.rsplit_once('.')?;
    let part = match module {
        "attn.to_q" => "img.q", "attn.to_k" => "img.k", "attn.to_v" => "img.v", "attn.to_out.0" => "img.o",
        "attn.norm_q" => "img.q_norm", "attn.norm_k" => "img.k_norm",
        "img_mlp.net.0.proj" => "img.mlp_up", "img_mlp.net.2" => "img.mlp_down",
        "attn.add_q_proj" => "txt.q", "attn.add_k_proj" => "txt.k", "attn.add_v_proj" => "txt.v",
        "attn.norm_added_q" => "txt.q_norm", "attn.norm_added_k" => "txt.k_norm",
        "attn.to_add_out" | "txt_mlp.net.0.proj" | "txt_mlp.net.2" if block == last => return None,
        "attn.to_add_out" => "txt.o",
        "txt_mlp.net.0.proj" => "txt.mlp_up", "txt_mlp.net.2" => "txt.mlp_down",
        _ => return None,
    };
    Some((format!("dit.block{block}.{part}.{kind}"), block as i32))
}

/// Lo que se usa para calcular las tablas de modulación en vez de guardarse.
fn is_modulation(name: &str) -> bool {
    name.starts_with("time_text_embed.") || name.starts_with("norm_out.linear.")
        || name.split('.').nth(2).map_or(false, |m| m == "img_mod" || m == "txt_mod")
}

/// Tensores que tiene que haber: el texto, embedding, norma final y 12 por capa; el DiT, 7 de fuera
/// más la tabla de `norm_out`, 30 por bloque (14 por corriente y las dos tablas) y 6 menos en el último.
pub fn expected_text(layers: usize) -> usize { 2 + 12 * layers }
pub fn expected_dit(blocks: usize) -> usize { 8 + 30 * blocks - 6 }

/// Los sigmas de Lightning: `linspace(1, 1/n, n)` con el desplazamiento exponencial de mu = log 3,
/// en FP32 como `FlowMatchEulerDiscreteScheduler`. El último, 0, no es un paso.
pub fn lightning_sigmas(steps: usize) -> Vec<f32> {
    let mu = 3f64.ln();
    (0..steps).map(|i| {
        let s = 1.0 - i as f64 * (1.0 - 1.0 / steps as f64) / (steps as f64 - 1.0).max(1.0);
        (mu.exp() / (mu.exp() + (1.0 / s - 1.0))) as f32
    }).collect()
}

/// El paso tal como lo recibe el DiT: `bf16(sigma · 1000) / 1000`, también en BF16.
pub fn dit_timestep(sigma: f32) -> f32 {
    bf16::from_f32(bf16::from_f32(sigma * 1000.0).to_f32() / 1000.0).to_f32()
}

/// El embebido sinusoidal de diffusers (`get_timestep_embedding`, 256 canales, coseno primero,
/// escala 1000), redondeado a BF16 como lo deja la tubería.
pub fn timestep_embedding(t: f32) -> Vec<f32> {
    let half = 128;
    let freqs: Vec<f32> = (0..half).map(|i| (-(10000f32.ln()) * i as f32 / half as f32).exp()).collect();
    let args: Vec<f32> = freqs.iter().map(|f| 1000.0 * (t * f)).collect();
    args.iter().map(|a| a.cos()).chain(args.iter().map(|a| a.sin())).map(|v| bf16::from_f32(v).to_f32()).collect()
}

fn round_bf16(v: f32) -> f32 { bf16::from_f32(v).to_f32() }
pub(crate) fn silu(v: f32) -> f32 { v / (1.0 + (-v).exp()) }

/// `W·x + b` con W de [salida, entrada] en el checkpoint, acumulando en FP32 y redondeando a BF16.
fn linear(reader: &SafetensorReader, prefix: &str, x: &[f32]) -> Result<Vec<f32>> {
    let name = format!("{prefix}.weight");
    let info = reader.tensor_info(&name).with_context(|| format!("falta {name}"))?;
    ensure!(info.shape.len() == 2 && info.shape[1] == x.len(), "{name}: forma {:?} y entrada {}", info.shape, x.len());
    let (rows, cols, dtype) = (info.shape[0], info.shape[1], info.dtype.clone());
    let w = reader.read_raw(&name)?;
    let bias = reader.read(&format!("{prefix}.bias"))?;
    Ok((0..rows).into_par_iter().map(|r| {
        let dot: f32 = (0..cols).map(|c| source_f32(w, &dtype, r * cols + c) * x[c]).sum();
        round_bf16(dot + bias[r])
    }).collect())
}

/// Las tablas de modulación, una fila por paso: la de cada bloque y corriente, y la de `norm_out`.
/// Devuelve también cuántos valores no caben exactos en FP16 (los diminutos pierden precisión).
fn modulation_tables(reader: &SafetensorReader, blocks: usize, sigmas: &[f32], inexact: &mut u64)
    -> Result<Vec<(String, i32, Vec<usize>, Vec<u8>)>> {
    let mut temb = Vec::new();
    for &sigma in sigmas {
        let projected = timestep_embedding(dit_timestep(sigma));
        let hidden: Vec<f32> = linear(reader, "time_text_embed.timestep_embedder.linear_1", &projected)?
            .into_iter().map(|v| round_bf16(silu(v))).collect();
        let emb = linear(reader, "time_text_embed.timestep_embedder.linear_2", &hidden)?;
        // Las tres modulaciones aplican SiLU a la entrada antes de su lineal.
        temb.push(emb.into_iter().map(|v| round_bf16(silu(v))).collect::<Vec<f32>>());
    }
    let mut table = |prefix: &str| -> Result<(Vec<usize>, Vec<u8>)> {
        let mut bytes = Vec::new();
        let mut width = 0;
        for x in &temb {
            let row = linear(reader, prefix, x)?;
            width = row.len();
            for v in row {
                let h = f16::from_f32(v);
                ensure!(h.is_finite(), "{prefix}: {v} se sale de FP16");
                if h.to_f32() != v { *inexact += 1; }
                bytes.extend_from_slice(&h.to_le_bytes());
            }
        }
        Ok((vec![temb.len(), width], bytes))
    };
    let mut out = Vec::new();
    for i in 0..blocks {
        for (stream, source) in [("img", "img_mod"), ("txt", "txt_mod")] {
            let (shape, bytes) = table(&format!("transformer_blocks.{i}.{source}.1"))?;
            out.push((format!("dit.block{i}.{stream}.mod"), i as i32, shape, bytes));
        }
    }
    let (shape, bytes) = table("norm_out.linear")?;
    out.push(("dit.norm_out.mod".into(), -1, shape, bytes));
    Ok(out)
}

/// De dónde salen los bytes de cada tensor planeado.
enum Origin {
    /// Del checkpoint tal cual.
    Source,
    /// Del checkpoint con la LoRA sumada.
    Fused,
    /// Calculado aquí, ya en FP16.
    Table(Vec<u8>),
    /// Una convolución causal 3D del VAE reducida a 2D: la última rebanada temporal del núcleo.
    LastFrame,
}

/// La última rebanada temporal de un núcleo `[salida, entrada, t, kh, kw]`, en sus bytes de origen.
fn last_frame(raw: &[u8], shape: &[usize], width: usize) -> Vec<u8> {
    let (pairs, t, plane) = (shape[0] * shape[1], shape[2], shape[3] * shape[4] * width);
    let mut out = Vec::with_capacity(pairs * plane);
    for p in 0..pairs {
        let at = (p * t + t - 1) * plane;
        out.extend_from_slice(&raw[at..at + plane]);
    }
    out
}

/// `W + alpha/rango · up·down`, en FP32. `prefix` es el nombre de la matriz en la LoRA; sin
/// `alpha`, la escala es 1.
pub(crate) fn fused(reader: &SafetensorReader, lora: &SafetensorReader, source: &str, prefix: &str) -> Result<Vec<f32>> {
    let mut w = reader.read(source)?;
    let down = lora.read(&format!("{prefix}.lora_down.weight"))?;
    let up = lora.read(&format!("{prefix}.lora_up.weight"))?;
    let alpha_name = format!("{prefix}.alpha");
    let alpha = if lora.tensor_info(&alpha_name).is_some() { Some(lora.read(&alpha_name)?[0]) } else { None };
    let shape = &reader.tensor_info(source).context("falta el peso")?.shape;
    let (rows, cols) = (shape[0], shape[1]);
    let rank = down.len() / cols;
    ensure!(rank * cols == down.len() && up.len() == rows * rank, "{prefix}: la LoRA no cuadra con {shape:?}");
    let scale = alpha.map_or(1.0, |a| a / rank as f32);
    w.par_chunks_mut(cols).enumerate().for_each(|(r, row)| {
        for k in 0..rank {
            let a = scale * up[r * rank + k];
            let d = &down[k * cols..(k + 1) * cols];
            for (y, &x) in row.iter_mut().zip(d) { *y += a * x; }
        }
    });
    Ok(w)
}

type Payload = (u64, u64, Vec<u64>, Vec<([u8; 16], u64)>);

fn write_payload(builder: &mut Builder, plan: &[Planned], origins: &[Origin], reader: &SafetensorReader,
                 lora: Option<&SafetensorReader>, inexact: &mut u64) -> Result<Payload> {
    let mut layout = Vec::with_capacity(plan.len());
    let mut end = 0u64;
    for t in plan { let at = align_up(end, TENSOR_ALIGN); layout.push(at); end = at + t.bytes; }
    let mut hashes = Vec::with_capacity(plan.len());
    let (at, _) = builder.payload(end, 4096, |w| {
        let mut written = 0u64;
        for ((t, &at), origin) in plan.iter().zip(&layout).zip(origins) {
            w.write_all(&vec![0u8; (at - written) as usize])?;
            let mut hashing = Hashing { inner: &mut *w, state: xxhash_rust::xxh3::Xxh3::new(), written: 0 };
            let source_hash = match origin {
                Origin::Source => {
                    let raw = reader.read_raw(&t.source)?;
                    let dtype = reader.tensor_info(&t.source).unwrap().dtype.clone();
                    *inexact += emit(&mut hashing, t, raw, &dtype, &[])?;
                    xxhash_rust::xxh3::xxh3_64(raw)
                }
                Origin::Fused => {
                    let prefix = t.source.strip_suffix(".weight").context("la LoRA solo toca pesos")?;
                    let values = fused(reader, lora.context("falta la LoRA")?, &t.source, prefix)?;
                    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                    emit(&mut hashing, t, &raw, "F32", &[])?;
                    xxhash_rust::xxh3::xxh3_64(reader.read_raw(&t.source)?)
                }
                Origin::LastFrame => {
                    let raw = reader.read_raw(&t.source)?;
                    let info = reader.tensor_info(&t.source).unwrap();
                    let width = if info.dtype == "F32" { 4 } else { 2 };
                    *inexact += emit(&mut hashing, t, &last_frame(raw, &info.shape, width), &info.dtype, &[])?;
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

pub(crate) fn planned(canonical: String, source: &str, layer: i32, shape: Vec<usize>, dtype: &'static str) -> Planned {
    let elements: u64 = shape.iter().map(|&d| d as u64).product();
    Planned { canonical, source: source.into(), layer, shape, change: Change::None, dtype, bytes: stored_bytes(dtype, elements), parts: vec![] }
}

/// La configuración TNIH del texto: un Qwen2 denso (sesgo en q/k/v, sin norma de q/k) por el camino
/// general del motor, con la norma final y sin cabeza. Solo texto: el mRoPE es el RoPE normal.
fn text_hints(text: &serde_json::Value, vocab: usize) -> Result<serde_json::Value> {
    let field = |key: &str| text[key].as_u64().with_context(|| format!("falta {key}"));
    let heads = field("num_attention_heads")?;
    let head_dim = field("hidden_size")? / heads;
    Ok(json!({
        "arch": "qwen2", "dtype": "fp16",
        "num_hidden_layers": field("num_hidden_layers")?, "hidden_size": field("hidden_size")?,
        "intermediate_size": field("intermediate_size")?, "vocab_size": vocab,
        "num_attention_heads": heads, "num_key_value_heads": field("num_key_value_heads")?,
        "head_dim": head_dim, "attention_type": "gqa", "attention_bias": true,
        "qkv_layout": "separate", "use_qk_norm": false, "parallel_attention": false, "kv_layout": "BHSD",
        "mlp_type": "swiglu", "mlp_activation": "silu", "mlp_bias": false,
        "norm_type": "rmsnorm", "norm_bias": false, "rms_norm_eps": text["rms_norm_eps"].as_f64().context("falta rms_norm_eps")?,
        "pre_norm": true, "final_norm": true,
        "rope_type": "default", "rope_theta": text["rope_theta"].as_f64().context("falta rope_theta")?,
        "partial_rotary_factor": 1.0, "rope_dim": head_dim, "rope_partial": false, "rope_interleaved": false,
        "tie_word_embeddings": false, "embedding_bias": false, "lm_head_bias": false,
        "max_position_embeddings": field("max_position_embeddings")?,
        "moe_enabled": false,
        "supports_flash_attention": false, "supports_paged_attention": false, "supports_sdpa": false
    }))
}

/// Lo que el `tokenizer.json` de un Qwen2 dice y `tokenizer/` no trae: BPE por bytes con la
/// expresión de pretokenizado de Qwen2 y NFC (la misma que el `tokenizer.json` de Qwen-Image-2.1).
/// El vocabulario y las uniones van vacíos: el constructor del HTF los toma de `vocab.json` y
/// `merges.txt`. Sin esto, el HTF partía el texto sin espacios.
fn qwen2_tokenizer_json() -> serde_json::Value {
    json!({
        "model": {"type": "BPE", "vocab": {}, "merges": []},
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex":
                "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
             "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]},
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "added_tokens": []
    })
}

/// El tokenizer HTF: `tokenizer/` (vocab.json, merges.txt, tokens añadidos) con `config.json` y
/// `generation_config.json` del codificador, y el `tokenizer.json` de Qwen2 si no viene.
fn tokenizer(model: &Path) -> Result<Vec<u8>> {
    let staging = std::env::temp_dir().join(format!("hnf10-qimage2512-tokenizer-{}", std::process::id()));
    std::fs::create_dir_all(&staging)?;
    let built = (|| -> Result<Vec<u8>> {
        for entry in std::fs::read_dir(model.join("tokenizer"))? {
            let entry = entry?;
            std::fs::copy(entry.path(), staging.join(entry.file_name()))?;
        }
        for name in ["config.json", "generation_config.json"] {
            let from = model.join("text_encoder").join(name);
            if from.exists() { std::fs::copy(from, staging.join(name))?; }
        }
        if !staging.join("tokenizer.json").exists() {
            std::fs::write(staging.join("tokenizer.json"), serde_json::to_vec(&qwen2_tokenizer_json())?)?;
        }
        crate::htf::build_htf(&staging)
    })();
    std::fs::remove_dir_all(&staging).ok();
    built
}

/// Solo el tokenizer, para comprobarlo sin convertir el modelo entero.
pub fn tokenizer_htf(model: &Path) -> Result<Vec<u8>> { tokenizer(model) }

pub(crate) fn read_json(path: &Path) -> Result<serde_json::Value> {
    serde_json::from_slice(&std::fs::read(path).with_context(|| format!("falta {}", path.display()))?)
        .with_context(|| format!("{} no es JSON", path.display()))
}

/// ¿Es un checkpoint de Qwen-Image (el MMDiT de dos corrientes) en formato diffusers?
pub fn is_qimage2512(model: &Path) -> bool {
    read_json(&model.join("model_index.json")).map_or(false, |m| m["_class_name"] == "QwenImagePipeline")
}


pub fn convert(o: &Options) -> Result<[u8; 16]> {
    ensure!(!o.out.exists(), "{} ya existe", o.out.display());
    ensure!(o.steps >= 2, "--pasos: al menos 2");
    let index = read_json(&o.model.join("model_index.json"))?;
    ensure!(index["_class_name"] == "QwenImagePipeline", "requiere un checkpoint de Qwen-Image (QwenImagePipeline)");
    let encoder = read_json(&o.model.join("text_encoder/config.json"))?;
    ensure!(encoder["model_type"] == "qwen2_5_vl", "el codificador de Qwen-Image que se conoce es un Qwen2.5-VL");
    let text = if encoder["text_config"].is_object() && encoder["text_config"]["hidden_size"].is_u64() { &encoder["text_config"] } else { &encoder };
    let dit = read_json(&o.model.join("transformer/config.json"))?;
    ensure!(dit["_class_name"] == "QwenImageTransformer2DModel", "transformer/ no es un QwenImageTransformer2DModel");
    ensure!(dit["guidance_embeds"] == false && dit["patch_size"].as_u64() == Some(2),
        "este DiT trae embebido de guía o parches distintos de 2: la conversión no lo conoce");
    ensure!(dit["use_additional_t_cond"].as_bool() != Some(true) && dit["zero_cond_t"].as_bool() != Some(true),
        "este DiT condiciona el tiempo con algo más que el paso: la modulación no se puede precalcular");
    let vae = read_json(&o.model.join("vae/config.json"))?;
    ensure!(vae["_class_name"] == "AutoencoderKLQwenImage", "vae/ no es un AutoencoderKLQwenImage");
    ensure!(vae["attn_scales"].as_array().map_or(false, |a| a.is_empty()), "el VAE que se conoce no tiene atención fuera del bloque medio");
    let layers = text["num_hidden_layers"].as_u64().context("falta num_hidden_layers")? as usize;
    let all_blocks = dit["num_layers"].as_u64().context("falta num_layers")? as usize;
    let blocks = o.max_blocks.map_or(all_blocks, |n| n.min(all_blocks));
    ensure!(blocks >= 1, "--bloques: al menos 1");
    // Con `max_blocks`, lo de los bloques que no entran se deja fuera sin más.
    let dropped = |name: &str| name.strip_prefix("transformer_blocks.").and_then(|r| r.split('.').next())
        .and_then(|i| i.parse::<usize>().ok()).map_or(false, |i| i >= blocks);

    let text_reader = SafetensorReader::from_folder(o.model.join("text_encoder"))?;
    let dit_reader = SafetensorReader::from_folder(o.model.join("transformer"))?;
    let vae_reader = SafetensorReader::from_folder(o.model.join("vae"))?;
    let lora = SafetensorReader::from_file(o.lora)?;
    let check_dtype = |name: &str, dtype: &str| -> Result<()> {
        ensure!(["BF16", "F16", "F32"].contains(&dtype), "{name}: dtype {dtype} no admitido"); Ok(())
    };

    let mut text_plan = Vec::new();
    for (name, info) in text_reader.iter_tensors() {
        if text_skipped(name) { continue; }
        check_dtype(name, &info.dtype)?;
        let (canonical, layer) = map_text(name).with_context(|| format!("{name}: tensor del codificador que esta conversión no conoce"))?;
        let dtype = o.levels.of(&canonical, &info.shape)?;
        text_plan.push(planned(canonical, name, layer, info.shape.clone(), dtype));
    }
    // El DiT: los tensores del checkpoint (con la LoRA donde la haya) y las tablas de modulación.
    let mut dit_plan = Vec::new();
    let mut lora_used = 0usize;
    for (name, info) in dit_reader.iter_tensors() {
        check_dtype(name, &info.dtype)?;
        if is_modulation(name) || dropped(name) { continue; }
        let Some((canonical, layer)) = map_dit(name, blocks - 1) else {
            ensure!(name.starts_with(&format!("transformer_blocks.{}.", blocks - 1)),
                "{name}: tensor del DiT que esta conversión no conoce");
            continue;
        };
        let dtype = o.levels.of(&canonical, &info.shape)?;
        let has_lora = name.strip_suffix(".weight").map_or(false, |p| lora.tensor_info(&format!("{p}.lora_down.weight")).is_some());
        if has_lora { lora_used += 1; }
        dit_plan.push((planned(canonical, name, layer, info.shape.clone(), dtype), if has_lora { 1 } else { 0 }));
    }
    let lora_total = lora.iter_tensors().filter(|(n, _)| n.ends_with(".lora_down.weight")).count();
    let lora_skipped = lora.iter_tensors().filter(|(n, _)| n.ends_with(".lora_down.weight"))
        .filter(|(n, _)| dropped(n) || map_dit(&n.replace(".lora_down.weight", ".weight"), blocks - 1).is_none()).count();
    ensure!(lora_used + lora_skipped == lora_total && lora_used > 0,
        "la LoRA trae {lora_total} matrices y se usan {lora_used} (más {lora_skipped} de la salida de texto del último bloque)");
    let sigmas = lightning_sigmas(o.steps);
    let mut table_inexact = 0u64;
    let tables = modulation_tables(&dit_reader, blocks, &sigmas, &mut table_inexact)?;
    let mut dit_entries: Vec<(Planned, Origin)> = dit_plan.into_iter()
        .map(|(p, f)| (p, if f == 1 { Origin::Fused } else { Origin::Source })).collect();
    for (canonical, layer, shape, bytes) in tables {
        dit_entries.push((planned(canonical, "", layer, shape, "fp16"), Origin::Table(bytes)));
    }
    // El VAE para una imagen: las convoluciones causales 3D se quedan en 2D con su última rebanada
    // temporal (las anteriores caen sobre el relleno de ceros) y las `time_conv`, que diffusers se
    // salta en el primer cuadro, no van.
    let mut vae_entries = Vec::new();
    for (name, info) in vae_reader.iter_tensors() {
        check_dtype(name, &info.dtype)?;
        if name.contains(".time_conv.") { continue; }
        if info.shape.len() == 5 {
            let shape = vec![info.shape[0], info.shape[1], info.shape[3], info.shape[4]];
            vae_entries.push((planned(format!("vae.{name}"), name, -1, shape, "fp16"), Origin::LastFrame));
        } else {
            vae_entries.push((planned(format!("vae.{name}"), name, -1, info.shape.clone(), "fp16"), Origin::Source));
        }
    }
    text_plan.sort_by(|a, b| (a.layer, &a.canonical).cmp(&(b.layer, &b.canonical)));
    vae_entries.sort_by(|a, b| a.0.canonical.cmp(&b.0.canonical));
    let (vae_plan, vae_origins): (Vec<Planned>, Vec<Origin>) = vae_entries.into_iter().unzip();
    dit_entries.sort_by(|a, b| (a.0.layer, &a.0.canonical).cmp(&(b.0.layer, &b.0.canonical)));
    let (dit_plan, dit_origins): (Vec<Planned>, Vec<Origin>) = dit_entries.into_iter().unzip();
    ensure!(text_plan.len() == expected_text(layers), "{} tensores del texto y se esperaban {}", text_plan.len(), expected_text(layers));
    ensure!(dit_plan.len() == expected_dit(blocks), "{} tensores del DiT y se esperaban {}", dit_plan.len(), expected_dit(blocks));
    for i in 0..blocks {
        let count = dit_plan.iter().filter(|t| t.canonical.starts_with(&format!("dit.block{i}."))).count();
        let want = if i + 1 == blocks { 24 } else { 30 };
        ensure!(count == want, "el bloque {i} trae {count} tensores y se esperaban {want}");
    }
    ensure!(vae_plan.iter().any(|t| t.canonical.starts_with("vae.decoder.")), "el VAE no trae decodificador");
    let text_origins: Vec<Origin> = text_plan.iter().map(|_| Origin::Source).collect();

    let embedding = text_plan.iter().find(|t| t.canonical == "text.token_embedding.weight").context("falta el embedding")?;
    let config = build_execution_hints_binary(&text_hints(text, embedding.shape[0])?)?;
    let tokenizer = tokenizer(o.model)?;
    ensure!(tokenizer.len() > 64, "falta el tokenizer");
    let template = std::fs::read(o.model.join("tokenizer/chat_template.jinja")).ok();
    let base_id = crate::base_id::compute(&o.model.join("transformer"))?;

    let mut inexact = table_inexact;
    let mut builder = Builder::create(o.out)?;
    let text_payload = write_payload(&mut builder, &text_plan, &text_origins, &text_reader, None, &mut inexact)?;
    let (tok_at, tok_hash) = builder.payload(tokenizer.len() as u64, 4096, |w| { w.write_all(&tokenizer)?; Ok(()) })?;
    let (cfg_at, cfg_hash) = builder.payload(config.len() as u64, 4096, |w| { w.write_all(&config)?; Ok(()) })?;
    let tpl = match &template {
        Some(bytes) => Some(builder.payload(bytes.len() as u64, 4096, |w| { w.write_all(bytes)?; Ok(()) })?),
        None => None,
    };
    let dit_payload = write_payload(&mut builder, &dit_plan, &dit_origins, &dit_reader, Some(&lora), &mut inexact)?;
    let vae_payload = write_payload(&mut builder, &vae_plan, &vae_origins, &vae_reader, None, &mut inexact)?;

    let mut md = Metadata::default();
    let add = |md: &mut Metadata, id: u32, kind: u32, name: &str, depends_on: Option<u32>, plan: &[Planned],
                   (at, size, layout, hashes): &Payload| {
        let first = md.tensors.len() as u32;
        for (i, t) in plan.iter().enumerate() {
            md.tensors.push(Tensor { name: t.canonical.clone(), component: id, layer: t.layer, dtype: t.dtype.into(),
                shape: t.shape.iter().map(|&d| d as u64).collect(), logical_last: *t.shape.last().unwrap_or(&1) as u64,
                offset: at + layout[i], size: t.bytes, experts: 0, hash: hashes[i].0, source: t.source.clone(),
                source_hash: hashes[i].1 });
        }
        md.components.push(Component { id, kind, required: true, name: name.into(), payload_offset: *at,
            payload_size: *size, alignment: 4096, weight_bytes: plan.iter().map(|t| t.bytes).sum(), memory: None,
            first_tensor: first, tensor_count: plan.len() as u32, depends_on, composite: [0; 16], bytes_hash: [0; 16] });
    };
    add(&mut md, 1, kind::TEXT, "codificador Qwen2.5-VL (texto)", None, &text_plan, &text_payload);
    let n = md.tensors.len() as u32;
    let blob = |id, kind, required, name: &str, offset, size: usize, hash| Component {
        id, kind, required, name: name.into(), payload_offset: offset, payload_size: size as u64, alignment: 4096,
        weight_bytes: 0, memory: None, first_tensor: n, tensor_count: 0, depends_on: None, composite: [0; 16], bytes_hash: hash };
    md.components.push(blob(2, kind::TOKENIZER, true, "tokenizer HTF3", tok_at, tokenizer.len(), tok_hash));
    md.components.push(blob(3, kind::CONFIG, true, "configuración TNIH", cfg_at, config.len(), cfg_hash));
    if let (Some((at, hash)), Some(bytes)) = (tpl, &template) {
        md.components.push(blob(4, kind::TEMPLATE, false, "chat_template.jinja", at, bytes.len(), hash));
    }
    add(&mut md, 5, kind::DIFFUSION, "difusión Qwen-Image-2512 (Lightning)", Some(1), &dit_plan, &dit_payload);
    add(&mut md, 6, kind::AUTOENCODER, "autoencoder Qwen-Image", None, &vae_plan, &vae_payload);

    let int = |from: &serde_json::Value, key: &str| -> Result<Value> {
        Ok(Value::Int(from[key].as_i64().with_context(|| format!("falta {key}"))?))
    };
    let listed = |from: &serde_json::Value, key: &str| -> Result<Value> {
        let values = from[key].as_array().with_context(|| format!("falta {key}"))?;
        Ok(Value::Str(values.iter().map(|v| {
            if let Some(b) = v.as_bool() { Ok(if b { "1".to_string() } else { "0".to_string() }) }
            else { v.as_f64().map(|x| x.to_string()).with_context(|| key.to_string()) }
        }).collect::<Result<Vec<_>>>()?.join(",")))
    };
    let heads = dit["num_attention_heads"].as_u64().context("falta num_attention_heads")?;
    let head_dim = dit["attention_head_dim"].as_u64().context("falta attention_head_dim")?;
    let mlp_hidden = dit_plan.iter().find(|t| t.canonical == "dit.block0.img.mlp_up.weight").context("falta el MLP")?.shape[0];
    let downsample = vae["temperal_downsample"].as_array().context("falta temperal_downsample")?.len();
    let properties: Vec<(&str, Value)> = vec![
        ("image_family", Value::Str("qimage2512".into())),
        // El prompt: plantilla en crudo con `{}` donde va el texto; se quitan sus primeros tokens.
        ("image_prompt_t2i", Value::Str(PROMPT.into())),
        ("image_prompt_drop", Value::Int(PROMPT_DROP)),
        ("image_prompt_max_tokens", Value::Int(1024)),
        ("dit_layers", Value::Int(blocks as i64)),
        ("dit_heads", Value::Int(heads as i64)),
        ("dit_head_dim", Value::Int(head_dim as i64)),
        ("dit_mlp_hidden", Value::Int(mlp_hidden as i64)),
        ("dit_in_channels", int(&dit, "in_channels")?),
        ("dit_out_channels", int(&dit, "out_channels")?),
        ("dit_patch", int(&dit, "patch_size")?),
        ("dit_context_dim", int(&dit, "joint_attention_dim")?),
        ("dit_rope_axes", listed(&dit, "axes_dims_rope")?),
        ("dit_rope_theta", Value::Real(10000.0)),
        ("dit_norm_eps", Value::Real(1e-6)),
        // Los pasos de Lightning; las tablas `*.mod` traen una fila por paso, en este orden.
        ("image_schedule", Value::Str("lightning".into())),
        ("image_sigmas", Value::Str(sigmas.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(","))),
        ("image_default_steps", Value::Int(o.steps as i64)),
        ("image_output_resolution", Value::Int(1024)),
        ("image_size_multiple", Value::Int(16)),
        ("vae_latent_channels", int(&vae, "z_dim")?),
        ("vae_base_dim", int(&vae, "base_dim")?),
        ("vae_dim_mult", listed(&vae, "dim_mult")?),
        ("vae_res_blocks", int(&vae, "num_res_blocks")?),
        ("vae_temporal_downsample", listed(&vae, "temperal_downsample")?),
        ("vae_scale", Value::Int(1 << downsample)),
        ("vae_latents_mean", listed(&vae, "latents_mean")?),
        ("vae_latents_std", listed(&vae, "latents_std")?),
    ];
    for (key, value) in properties {
        md.properties.push((3, Property { key: key.into(), value }));
    }
    for i in 0..md.components.len() { md.components[i].composite = md.composite(&md.components[i]); }

    let identity = md.identity();
    let lora_name = o.lora.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    md.provenance.push(Step { kind: step::CONVERT, state: step::COMPLETE, tool: "hnf10 convert".into(),
        version: env!("CARGO_PKG_VERSION").into(), commit: o.commit.into(), input: [0; 16], output: identity,
        calibration: String::new(), touched: vec![], params: vec![
            Property { key: "family".into(), value: Value::Str("qimage2512".into()) },
            Property { key: "profile".into(), value: Value::Str(o.levels.describe()) },
            Property { key: "lora".into(), value: Value::Str(lora_name) },
            Property { key: "lora_matrices".into(), value: Value::Int(lora_used as i64) },
            Property { key: "steps".into(), value: Value::Int(o.steps as i64) },
            Property { key: "blocks".into(), value: Value::Str(format!("{blocks} de {all_blocks}")) },
            Property { key: "fp16_inexact_values".into(), value: Value::Int(inexact as i64) },
            Property { key: "base_id".into(), value: Value::Str(base_id) },
            Property { key: "source_model".into(), value: Value::Str(o.model.display().to_string()) },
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
    fn text_names() {
        assert_eq!(map_text("model.embed_tokens.weight"), Some(("text.token_embedding.weight".into(), -1)));
        assert_eq!(map_text("model.norm.weight"), Some(("text.final_norm.weight".into(), -1)));
        assert_eq!(map_text("model.layers.27.self_attn.k_proj.bias"), Some(("text.layer27.attn.k_proj.bias".into(), 27)));
        assert_eq!(map_text("model.layers.0.mlp.down_proj.weight"), Some(("text.layer0.mlp.down.weight".into(), 0)));
        assert!(map_text("lm_head.weight").is_none() && text_skipped("lm_head.weight"));
        assert!(text_skipped("visual.blocks.0.attn.qkv.weight"));
        assert_eq!(expected_text(28), 338);
    }

    #[test]
    fn dit_names_streams_and_last_block() {
        assert_eq!(map_dit("transformer_blocks.3.attn.to_out.0.weight", 59), Some(("dit.block3.img.o.weight".into(), 3)));
        assert_eq!(map_dit("transformer_blocks.3.attn.add_k_proj.bias", 59), Some(("dit.block3.txt.k.bias".into(), 3)));
        assert_eq!(map_dit("transformer_blocks.3.attn.norm_added_q.weight", 59), Some(("dit.block3.txt.q_norm.weight".into(), 3)));
        assert_eq!(map_dit("transformer_blocks.3.img_mlp.net.0.proj.weight", 59), Some(("dit.block3.img.mlp_up.weight".into(), 3)));
        assert_eq!(map_dit("transformer_blocks.3.txt_mlp.net.2.bias", 59), Some(("dit.block3.txt.mlp_down.bias".into(), 3)));
        assert_eq!(map_dit("transformer_blocks.59.attn.to_add_out.weight", 59), None);
        assert_eq!(map_dit("transformer_blocks.59.txt_mlp.net.0.proj.weight", 59), None);
        assert_eq!(map_dit("transformer_blocks.59.attn.add_q_proj.weight", 59), Some(("dit.block59.txt.q.weight".into(), 59)));
        assert_eq!(map_dit("txt_norm.weight", 59), Some(("dit.txt_norm.weight".into(), -1)));
        assert_eq!(map_dit("proj_out.bias", 59), Some(("dit.proj_out.bias".into(), -1)));
        assert!(map_dit("transformer_blocks.3.img_mod.1.weight", 59).is_none() && is_modulation("transformer_blocks.3.img_mod.1.weight"));
        assert!(is_modulation("norm_out.linear.bias") && is_modulation("time_text_embed.timestep_embedder.linear_1.weight"));
        assert!(!is_modulation("transformer_blocks.3.attn.to_q.weight"));
        assert_eq!(expected_dit(60), 1802);
    }

    /// Los valores de diffusers (`FlowMatchEulerDiscreteScheduler` con la configuración de
    /// Lightning, `get_timestep_embedding`), sacados con el diffusers de la referencia.
    #[test]
    fn lightning_schedule_matches_diffusers() {
        let sigmas = lightning_sigmas(8);
        let want = [1.0, 0.954_545_5, 0.9, 0.833_333_4, 0.75, 0.642_857_1, 0.5, 0.3];
        for (a, b) in sigmas.iter().zip(want) { assert!((a - b).abs() < 1e-6, "{a} {b}"); }
        let t: Vec<f32> = sigmas.iter().map(|&s| dit_timestep(s)).collect();
        assert_eq!(t, [1.0, 0.957_031_25, 0.898_437_5, 0.832_031_25, 0.753_906_25, 0.644_531_25, 0.5, 0.300_781_25]);
        let e = timestep_embedding(0.957_031_25);
        let want = [(0, -0.404_367_33), (1, -0.055_002_704), (127, 0.994_716_3), (128, 0.914_596_7), (129, -0.998_486_2), (255, 0.102_662_11)];
        for (i, v) in want { assert!((e[i] - v).abs() < 4e-3, "{i}: {} frente a {v}", e[i]); }
    }

    /// Con el checkpoint a mano: `QIMAGE2512=<carpeta> QIMAGE2512_HTF=<salida> cargo test -- --ignored`
    /// escribe el HTF para compararlo con el tokenizer de transformers (`test_tokenizer` del motor).
    #[test]
    #[ignore]
    fn writes_the_tokenizer_of_a_real_checkpoint() {
        let model = std::env::var("QIMAGE2512").expect("QIMAGE2512");
        let out = std::env::var("QIMAGE2512_HTF").expect("QIMAGE2512_HTF");
        std::fs::write(out, tokenizer_htf(Path::new(&model)).unwrap()).unwrap();
    }

    /// Un .npy de fp32 (el de la referencia `tools/qimage/qimage2512_ref.py` del motor).
    fn npy_f32(path: &Path) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap();
        let header = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        bytes[10 + header..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    /// Con un HNF y la referencia de diffusers: `QIMAGE2512_HNF=<hnf> QIMAGE2512_REF=<carpeta>
    /// cargo test -- --ignored tables`. Las tablas de modulación tienen que ser las salidas de
    /// `img_mod` y `txt_mod` de diffusers en cada paso (`step{i}_mod_block{j}.npy`).
    #[test]
    #[ignore]
    fn tables_match_the_reference_modulation() {
        let hnf = std::env::var("QIMAGE2512_HNF").expect("QIMAGE2512_HNF");
        let reference = std::path::PathBuf::from(std::env::var("QIMAGE2512_REF").expect("QIMAGE2512_REF"));
        let opened = open(Path::new(&hnf)).unwrap();
        let data = std::fs::read(&hnf).unwrap();
        let table = |name: &str| -> (Vec<usize>, Vec<f32>) {
            let t = opened.metadata.tensors.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("falta {name}"));
            let raw = &data[t.offset as usize..(t.offset + t.size) as usize];
            (t.shape.iter().map(|&d| d as usize).collect(), raw.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect())
        };
        let mut worst = 0f32;
        // Los bloques que traiga la referencia (el primero y el último).
        let mut blocks: Vec<usize> = std::fs::read_dir(&reference).unwrap().filter_map(|e| {
            e.ok()?.file_name().to_str()?.strip_prefix("step0_mod_block")?.strip_suffix(".npy")?.parse().ok()
        }).collect();
        blocks.sort();
        assert!(!blocks.is_empty(), "la referencia no trae step0_mod_block*.npy");
        for block in blocks {
            let (shape, img) = table(&format!("dit.block{block}.img.mod"));
            let (_, txt) = table(&format!("dit.block{block}.txt.mod"));
            let width = shape[1];
            for step in 0..shape[0] {
                let want = npy_f32(&reference.join(format!("step{step}_mod_block{block}.npy")));
                for (stream, got) in [(0, &img), (1, &txt)] {
                    let w = &want[stream * width..(stream + 1) * width];
                    let g = &got[step * width..(step + 1) * width];
                    let num: f32 = w.iter().zip(g).map(|(a, b)| (a - b) * (a - b)).sum();
                    let den: f32 = w.iter().map(|a| a * a).sum();
                    let rel = (num / den).sqrt();
                    println!("bloque {block} paso {step} {}: {:.4} %", ["img", "txt"][stream], 100.0 * rel);
                    worst = worst.max(rel);
                }
            }
        }
        // Las tablas van por la tubería en BF16 y la referencia en FP32: lo que se aparten tiene que
        // ser redondeo de BF16, no otra cosa.
        assert!(worst < 0.01, "la tabla se aparta un {:.3} % de diffusers", 100.0 * worst);
    }

    #[test]
    fn causal_kernels_keep_their_last_frame() {
        // [2 salidas, 1 entrada, t = 3, 1, 2] en bytes de 2: cada par (salida, entrada) guarda t = 2.
        let raw: Vec<u8> = (0..12u8).flat_map(|v| [v, 0]).collect();
        let out = last_frame(&raw, &[2, 1, 3, 1, 2], 2);
        assert_eq!(out, vec![4, 0, 5, 0, 10, 0, 11, 0]);
    }

    #[test]
    fn levels_keep_vae_norms_and_img_in_in_fp16() {
        let l = Levels::parse("todo=hq8,dit=hq31_g16").unwrap();
        assert_eq!(l.of("dit.block0.img.q.weight", &[3072, 3072]).unwrap(), "hq31_g16");
        assert_eq!(l.of("dit.block0.img.q.bias", &[3072]).unwrap(), "fp16");
        assert_eq!(l.of("dit.txt_in.weight", &[3072, 3584]).unwrap(), "hq8");
        assert_eq!(l.of("dit.img_in.weight", &[3072, 64]).unwrap(), "fp16");
        assert_eq!(l.of("dit.block0.img.mod", &[8, 18432]).unwrap(), "fp16");
        assert_eq!(l.of("text.layer0.attn.q_proj.weight", &[3584, 3584]).unwrap(), "hq8");
        assert!(Levels::parse("dit=hq3").is_err());
    }
}
