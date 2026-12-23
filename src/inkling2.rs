//! Conversión de Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`, `model_type: inkling2_loop`) a HNFv10.
//!
//! El checkpoint va con sus nombres originales (`model.llm.*`), no con los de transformers. La
//! referencia es `models/inkling2_loop` de transformers; el renombrado y la descuantización están en
//! su `conversion_mapping.py` (`inkling2`, `inkling2_text`, `inkling2_loop_text`) y en
//! `Inkling2LoopDequantizeExperts`. La torre de visión va en su propio componente
//! (`inkling2_vision.rs`); el MTP (`mtp.safetensors`) queda fuera: el motor no lo usa.
//!
//! Nombres canónicos (todo bajo `text.`):
//!
//! | checkpoint (`model.llm.`) | canónico | |
//! |---|---|---|
//! | `embed.weight`, `unembed.weight` | `token_embedding.weight`, `lm_head.weight` | sin las filas de relleno (`unpadded_vocab_size`) |
//! | `embed_norm.weight`, `norm.weight` | `embed_norm.weight`, `final_norm.weight` | RMSNorm con el peso tal cual |
//! | `attn_res.output_query` | `res.final_query` | FP32 |
//! | `middle_cycle_cross_pass_queries`, `..._kv_queries` | `loop.message_queries` `[capas del bucle, 4, H]` | q, k, v, mlp; FP32 |
//! | `layers.N.attn.wq_du`, `wk_dv`, `wv_dv`, `wo_ud` | `layerN.attn.q_proj`, `k_proj`, `v_proj`, `o_proj` | |
//! | `attn.gate_attn`, `attn_sink_proj`, `wr_du` | `attn.gate`, `attn.sink`, `attn.rel_proj` | |
//! | `attn.rel_logits_proj.proj` `[d_rel, alcance]` | `attn.rel_table` | |
//! | `attn.q_l2_clip.scale`, `rel_l2_clip.scale` | `attn.q_scale`, `attn.rel_scale` | `[cabezas, dim]` |
//! | `attn.k_sconv.weight` `[C, 1, K]` | `attn.k_conv.weight` `[C, K]` | locales; igual `v` |
//! | `attn.k_sconv.static_w` `[K, C]`, `weight_proj` | `attn.k_conv.static`, `attn.k_conv.proj.weight` | globales: tomas dinámicas |
//! | `attn_sconv.weight`, `mlp_sconv.weight` | `attn_conv.weight`, `mlp_conv.weight` `[H, K]` | tras la atención y tras el MLP |
//! | `attn_norm`, `q/k/v_input_norm`, `mlp_norm` | `ln_attn_in`, `ln_q_in`, `ln_k_in`, `ln_v_in`, `ln_attn_out` | |
//! | `attn_res.attn_queries.{N-1}`, `mlp_queries.N` | `layerN.res.attn_query` (`[H]` o `[3, H]`), `res.mlp_query` | FP32 |
//! | `controllers.{attn,k,v,mlp}.{down,forget,gain}_weight` | `layerN.msg.{q,k,v,mlp}.{down,forget,gain}.weight` | capas del bucle |
//! | `mlp.gate.weight`, `mlp.gate.bias` | `moe.router.weight`, `moe.router.bias` (FP32) | |
//! | `mlp.experts.w13_weight`, `w2_weight` (+ escalas) | `moe.experts.gate_up.weight` `[E, 2I, H]`, `moe.experts.down.weight` `[E, H, I]` | descuantizados, o tal cual con `experts=original` |
//! | `mlp.experts.w13_weight_amax`… (NVFP4, `experts=original`) | `moe.expert_factors.gate_up`, `.down` `[E]` | FP32, amax / denominador |
//!
//! Los expertos vienen en NVFP4 (dos E2M1 por byte, el par en el nibble bajo; una escala E4M3 por
//! 16; factor por experto `amax / outer_scale_denominator`) o en MXFP8 (E4M3 con una escala E8M0
//! por 32), y se descuantizan a FP32 antes de pasarlos a su escalón. `w13` viene intercalado (fila
//! par gate, impar up); se guarda con todas las gate y luego todas las up, como el MoE de Qwen. Con
//! HQ44, si el intermedio no es múltiplo de 256, `down` lleva columnas de ceros hasta serlo
//! (`logical_last` dice las de verdad), como en Gemma.
//!
//! Lo que el checkpoint trae en FP32 (las consultas del residuo y de los mensajes, el sesgo del
//! enrutador) se queda en FP32; lo demás pequeño, en FP16.
use crate::file::{open, verify_tensors, Builder};
use crate::format::align_up;
use crate::hints::binary::build_execution_hints_binary;
use crate::metadata::{kind, step, Component, Metadata, Property, Step, Tensor, Value};
use crate::qwen35::Hashing;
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
}

/// ¿Es un checkpoint de Inkling 2 (bucle) con sus nombres originales?
pub fn is_inkling2(model: &Path) -> bool {
    std::fs::read(model.join("config.json")).ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .map_or(false, |c| c["model_type"] == "inkling2_loop")
}

/// El escalón de cada grupo de matrices: embedding, cabeza, atención (q, k, v, o y la puerta) y
/// expertos. Lo demás va en FP16 o FP32.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Levels {
    pub emb: &'static str, pub head: &'static str, pub attn: &'static str, pub experts: &'static str,
    /// Con `experts=original`, el `gate_up` de las capas que vienen en MXFP8 (8,25 bits): tal cual
    /// (`original`) o recuantizado (`hq52`, 5,75 bits). Su `down` va siempre tal cual.
    pub mxfp8_gate_up: &'static str,
}

impl Levels {
    pub fn fp16() -> Self { Levels { emb: "fp16", head: "fp16", attn: "fp16", experts: "fp16", mxfp8_gate_up: "original" } }

    /// `grupo=escalón` separados por comas sobre una base en FP16. Grupos: `emb`, `head`, `attn`,
    /// `experts`, `mxfp8_gate_up` y `todo` (los tres primeros). Escalones: `fp16`, `hq8`, `hq52`, `hq44`; los
    /// expertos, `fp16`, `hq44` u `original`: tal como vienen (NVFP4 y MXFP8), sin recuantizar.
    pub fn parse(spec: &str) -> Result<Self> {
        let mut levels = Levels::fp16();
        for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (group, level) = part.split_once('=').with_context(|| format!("«{part}»: se espera grupo=escalón"))?;
            let level = match level {
                "fp16" => "fp16", "hq8" => "hq8", "hq52" => "hq52", "hq44" => crate::hqs::v4::DTYPE,
                "original" if group == "experts" || group == "mxfp8_gate_up" => "original",
                other => bail!("escalón desconocido: {other} (fp16, hq8, hq52, hq44; los expertos, también original)"),
            };
            match group {
                "emb" => levels.emb = level, "head" => levels.head = level, "attn" => levels.attn = level,
                "experts" => levels.experts = level,
                "mxfp8_gate_up" => levels.mxfp8_gate_up = level,
                "todo" => levels = Levels { emb: level, head: level, attn: level, ..levels },
                other => bail!("grupo desconocido: {other} (emb, head, attn, experts o todo)"),
            }
        }
        ensure!(levels.mxfp8_gate_up == "original" || levels.experts == "original",
            "mxfp8_gate_up solo tiene sentido con experts=original");
        ensure!(["fp16", crate::hqs::v4::DTYPE, "original"].contains(&levels.experts),
            "los expertos solo van en fp16, hq44 u original: el MoE del motor no lee otro escalón");
        Ok(levels)
    }

    pub fn describe(&self) -> String {
        let fp8 = if self.mxfp8_gate_up == "original" { String::new() } else { format!(",mxfp8_gate_up={}", self.mxfp8_gate_up) };
        format!("emb={},head={},attn={},experts={}{fp8}", self.emb, self.head, self.attn, self.experts)
    }
}

/// De dónde salen los valores de un tensor.
#[derive(Clone, Debug, PartialEq)]
enum Source {
    /// Tal cual (una convolución `[C, 1, K]` se lee como `[C, K]`).
    Plain(String),
    /// Las primeras filas (sin el relleno del vocabulario).
    Rows(String, usize),
    /// Las consultas de los mensajes: `[2L, H]` (q, mlp) y `[2L, H]` (k, v) → `[L, 4, H]` (q, k, v, mlp).
    Messages(String, String),
    /// Los expertos de una capa: `w13` (true) o `w2`, con sus escalas si las hay.
    Experts(i32, bool),
    /// El factor FP32 de cada experto NVFP4 (amax / denominador) de `w13` o `w2`.
    ExpertFactor(i32, bool),
}

#[derive(Clone, Debug)]
struct Item {
    canonical: String, layer: i32, source: Source, shape: Vec<usize>, logical_last: usize, dtype: &'static str, bytes: u64,
}

/// Nombre canónico (sin `text.`) de un tensor del checkpoint que se copia tal cual, con su capa.
fn map_tensor(name: &str) -> Option<(String, i32)> {
    let rest = name.strip_prefix("model.llm.")?;
    let global = |c: &str| Some((c.to_string(), -1));
    match rest {
        "embed_norm.weight" => return global("embed_norm.weight"),
        "norm.weight" => return global("final_norm.weight"),
        "attn_res.output_query" => return global("res.final_query"),
        _ => {}
    }
    if let Some(i) = rest.strip_prefix("attn_res.attn_queries.") {
        let layer = i.parse::<i32>().ok()? + 1;
        return Some((format!("layer{layer}.res.attn_query"), layer));
    }
    if let Some(i) = rest.strip_prefix("attn_res.mlp_queries.") {
        let layer = i.parse::<i32>().ok()?;
        return Some((format!("layer{layer}.res.mlp_query"), layer));
    }
    let (index, part) = rest.strip_prefix("layers.")?.split_once('.')?;
    let layer: i32 = index.parse().ok()?;
    let canonical = match part {
        "attn.wq_du.weight" => "attn.q_proj.weight".into(),
        "attn.wk_dv.weight" => "attn.k_proj.weight".into(),
        "attn.wv_dv.weight" => "attn.v_proj.weight".into(),
        "attn.wo_ud.weight" => "attn.o_proj.weight".into(),
        "attn.gate_attn.weight" => "attn.gate.weight".into(),
        "attn.attn_sink_proj.weight" => "attn.sink.weight".into(),
        "attn.wr_du.weight" => "attn.rel_proj.weight".into(),
        "attn.rel_logits_proj.proj" => "attn.rel_table".into(),
        "attn.q_l2_clip.scale" => "attn.q_scale".into(),
        "attn.rel_l2_clip.scale" => "attn.rel_scale".into(),
        "attn.k_sconv.weight" => "attn.k_conv.weight".into(),
        "attn.v_sconv.weight" => "attn.v_conv.weight".into(),
        "attn.k_sconv.static_w" => "attn.k_conv.static".into(),
        "attn.v_sconv.static_w" => "attn.v_conv.static".into(),
        "attn.k_sconv.weight_proj" => "attn.k_conv.proj.weight".into(),
        "attn.v_sconv.weight_proj" => "attn.v_conv.proj.weight".into(),
        "attn_sconv.weight" => "attn_conv.weight".into(),
        "mlp_sconv.weight" => "mlp_conv.weight".into(),
        "attn_norm.weight" => "ln_attn_in.weight".into(),
        "q_input_norm.weight" => "ln_q_in.weight".into(),
        "k_input_norm.weight" => "ln_k_in.weight".into(),
        "v_input_norm.weight" => "ln_v_in.weight".into(),
        "mlp_norm.weight" => "ln_attn_out.weight".into(),
        "mlp.gate.weight" => "moe.router.weight".into(),
        "mlp.gate.bias" => "moe.router.bias".into(),
        _ => {
            let (who, what) = part.strip_prefix("controllers.")?.split_once('.')?;
            let who = match who { "attn" => "q", "k" => "k", "v" => "v", "mlp" => "mlp", _ => return None };
            let what = what.strip_suffix("_weight")?;
            if !matches!(what, "down" | "forget" | "gain") { return None; }
            format!("msg.{who}.{what}.weight")
        }
    };
    Some((format!("layer{layer}.{canonical}"), layer))
}

/// Las piezas de los expertos de una capa: (capa, w13?, sufijo) de `mlp.experts.w13_weight_scale`…
fn expert_part(name: &str) -> Option<(i32, bool, &str)> {
    let (index, part) = name.strip_prefix("model.llm.layers.")?.split_once('.')?;
    let part = part.strip_prefix("mlp.experts.")?;
    let (w13, suffix) = if let Some(s) = part.strip_prefix("w13_weight") { (true, s) }
        else if let Some(s) = part.strip_prefix("w2_weight") { (false, s) } else { return None };
    if !matches!(suffix, "" | "_scale" | "_amax" | "_outer_scale_denominator") { return None; }
    Some((index.parse().ok()?, w13, suffix))
}

fn skipped(name: &str) -> bool {
    name.starts_with("model.visual.") || name.starts_with("mtp.") || !name.starts_with("model.")
}

const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Un FP8 E4M3 (sin infinitos; 0x7F y 0xFF son NaN).
fn e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = ((b >> 3) & 0xF) as i32;
    let mant = (b & 7) as f32;
    if exp == 0xF && b & 7 == 7 { return f32::NAN; }
    sign * if exp == 0 { mant / 8.0 * 2f32.powi(-6) } else { (1.0 + mant / 8.0) * 2f32.powi(exp - 7) }
}

pub(crate) fn to_f32(raw: &[u8], dtype: &str) -> Result<Vec<f32>> {
    Ok(match dtype {
        "F32" => raw.par_chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        "BF16" => raw.par_chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        "F16" => raw.par_chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        other => bail!("dtype {other} no admitido aquí"),
    })
}

/// Los expertos de una capa descuantizados: `[E, filas, columnas]` en f32, de uno en uno.
struct Experts<'a> {
    weight: &'a [u8], dtype: String, scale: Option<&'a [u8]>, factor: Vec<f32>,
    experts: usize, rows: usize, cols: usize, nvfp4: bool,
}

impl<'a> Experts<'a> {
    fn open(reader: &'a SafetensorReader, layer: i32, w13: bool) -> Result<Self> {
        let base = format!("model.llm.layers.{layer}.mlp.experts.{}_weight", if w13 { "w13" } else { "w2" });
        let info = reader.tensor_info(&base).with_context(|| format!("falta {base}"))?;
        ensure!(info.shape.len() == 3, "{base}: se esperaba [expertos, filas, columnas]");
        let (experts, rows, stored) = (info.shape[0], info.shape[1], info.shape[2]);
        let weight = reader.read_raw(&base)?;
        let amax = reader.tensor_info(&format!("{base}_amax")).is_some();
        let scale = match reader.tensor_info(&format!("{base}_scale")) {
            Some(_) => Some(reader.read_raw(&format!("{base}_scale"))?), None => None,
        };
        let (nvfp4, cols, factor) = if amax {
            ensure!(info.dtype == "U8", "{base}: NVFP4 en {} y no en U8", info.dtype);
            let amax = to_f32(reader.read_raw(&format!("{base}_amax"))?, "F32")?;
            let den = to_f32(reader.read_raw(&format!("{base}_outer_scale_denominator"))?, "F32")?;
            ensure!(amax.len() == experts && den.len() == 1, "{base}: amax o denominador que no cuadran");
            ensure!(scale.map_or(false, |s| s.len() == experts * rows * stored * 2 / 16), "{base}: escalas de NVFP4 que no cuadran");
            (true, stored * 2, amax.iter().map(|a| a / den[0]).collect())
        } else if scale.is_some() {
            ensure!(info.dtype == "F8_E4M3", "{base}: MXFP8 en {} y no en F8_E4M3", info.dtype);
            ensure!(stored % 32 == 0 && scale.unwrap().len() == experts * rows * stored / 32, "{base}: escalas de MXFP8 que no cuadran");
            (false, stored, vec![])
        } else {
            ensure!(["BF16", "F16", "F32"].contains(&info.dtype.as_str()), "{base}: dtype {} no admitido", info.dtype);
            (false, stored, vec![])
        };
        Ok(Experts { weight, dtype: info.dtype.clone(), scale, factor, experts, rows, cols, nvfp4 })
    }

    /// El experto `e` tal como viene: cada fila, sus códigos y detrás sus escalas (NVFP4, E2M1 y una
    /// E4M3 por 16; MXFP8, E4M3 y una E8M0 por 32), sin relleno. Con `w13`, las filas salen de su
    /// intercalado (gate y luego up). Sin recuantizar: solo se reordena.
    fn packed(&self, e: usize, w13: bool) -> Result<Vec<u8>> {
        let scale = self.scale.context("los expertos sin escalas no tienen formato original")?;
        ensure!(self.cols % 32 == 0, "las filas de los expertos tienen que ser múltiplo de 32 columnas");
        let (codes_row, scales_row) = if self.nvfp4 { (self.cols / 2, self.cols / 16) } else { (self.cols, self.cols / 32) };
        let (codes, scales) = (&self.weight[e * self.rows * codes_row..], &scale[e * self.rows * scales_row..]);
        let mut out = vec![0u8; self.rows * (codes_row + scales_row)];
        let half = self.rows / 2;
        out.par_chunks_mut(codes_row + scales_row).enumerate().for_each(|(r, row)| {
            let from = if !w13 { r } else if r < half { 2 * r } else { 2 * (r - half) + 1 };
            row[..codes_row].copy_from_slice(&codes[from * codes_row..(from + 1) * codes_row]);
            row[codes_row..].copy_from_slice(&scales[from * scales_row..(from + 1) * scales_row]);
        });
        Ok(out)
    }

    fn expert(&self, e: usize) -> Result<Vec<f32>> {
        let n = self.rows * self.cols;
        if self.nvfp4 {
            let codes = &self.weight[e * n / 2..(e + 1) * n / 2];
            let scale = &self.scale.unwrap()[e * n / 16..(e + 1) * n / 16];
            let factor = self.factor[e];
            return Ok((0..n).into_par_iter().map(|i| {
                let byte = codes[i / 2];
                let code = if i % 2 == 0 { byte & 0xF } else { byte >> 4 };
                let v = E2M1[(code & 7) as usize] * if code & 8 != 0 { -1.0 } else { 1.0 };
                v * e4m3(scale[i / 16]) * factor
            }).collect());
        }
        if let Some(scale) = self.scale {
            let values = &self.weight[e * n..(e + 1) * n];
            let scale = &scale[e * n / 32..(e + 1) * n / 32];
            return Ok((0..n).into_par_iter().map(|i| e4m3(values[i]) * 2f32.powi(scale[i / 32] as i32 - 127)).collect());
        }
        let width = if self.dtype == "F32" { 4 } else { 2 };
        to_f32(&self.weight[e * n * width..(e + 1) * n * width], &self.dtype)
    }
}

/// gate_up intercalado (fila par gate, impar up) → todas las gate y luego todas las up.
fn deinterleave(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let half = rows / 2;
    let mut out = vec![0f32; values.len()];
    out.par_chunks_mut(cols).enumerate().for_each(|(r, row)| {
        let from = if r < half { 2 * r } else { 2 * (r - half) + 1 };
        row.copy_from_slice(&values[from * cols..(from + 1) * cols]);
    });
    out
}

fn pad_columns(values: Vec<f32>, cols: usize, physical: usize) -> Vec<f32> {
    if physical == cols { return values; }
    let mut out = vec![0f32; values.len() / cols * physical];
    out.par_chunks_mut(physical).zip(values.par_chunks(cols)).for_each(|(dst, src)| dst[..cols].copy_from_slice(src));
    out
}

fn stored_bytes(dtype: &str, elements: u64) -> u64 {
    match dtype {
        "fp32" => elements * 4,
        "nvfp4" => elements / 32 * 18,
        "mxfp8" => elements / 32 * 33,
        other => crate::qwen35::stored_bytes(other, elements),
    }
}

/// Escribe valores en su dtype; devuelve cuántos no caben exactos en FP16.
fn write_values(w: &mut dyn Write, dtype: &str, values: &[f32], row: usize, canonical: &str) -> Result<u64> {
    ensure!(values.par_iter().all(|v| v.is_finite()), "{canonical}: valores no finitos");
    match dtype {
        "fp32" => { w.write_all(&values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?; Ok(0) }
        "fp16" => {
            let halves: Vec<f16> = values.par_iter().map(|&v| f16::from_f32(v)).collect();
            ensure!(halves.iter().all(|h| h.is_finite()), "{canonical}: valor fuera de FP16");
            let inexact = values.iter().zip(&halves).filter(|(v, h)| h.to_f32() != **v).count() as u64;
            w.write_all(&halves.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>())?;
            Ok(inexact)
        }
        "hq8" => { w.write_all(&crate::hqs::quantize_hq8(values))?; Ok(0) }
        "hq52" => { w.write_all(&crate::hqs::quantize_hq52(values))?; Ok(0) }
        _ => { w.write_all(&crate::hqs::v4::quantize(values, row, &[])?)?; Ok(0) }
    }
}

/// La configuración de texto que entiende el motor. Lo propio de Inkling va en las propiedades.
fn text_hints(text: &serde_json::Value, vocab: usize) -> Result<serde_json::Value> {
    let field = |key: &str| text[key].as_u64().with_context(|| format!("falta {key}"));
    Ok(json!({
        "arch": "inkling2", "dtype": "fp16",
        "num_hidden_layers": field("num_hidden_layers")?, "hidden_size": field("hidden_size")?,
        "intermediate_size": field("intermediate_size")?, "vocab_size": vocab,
        "num_attention_heads": field("num_attention_heads")?, "num_key_value_heads": field("num_key_value_heads")?,
        "head_dim": field("head_dim")?, "attention_type": "gqa", "attention_bias": false,
        "qkv_layout": "separate", "use_qk_norm": false, "parallel_attention": false, "kv_layout": "BHSD",
        "mlp_type": "swiglu", "mlp_activation": "silu", "mlp_bias": false,
        "norm_type": "rmsnorm", "norm_bias": false, "rms_norm_eps": text["rms_norm_eps"].as_f64().context("falta rms_norm_eps")?,
        "pre_norm": true, "final_norm": true, "rope_type": "none", "rope_theta": 0.0, "partial_rotary_factor": 1.0,
        "rope_dim": 0, "rope_partial": false, "rope_interleaved": false, "tie_word_embeddings": false,
        "embedding_bias": false, "lm_head_bias": false,
        "max_position_embeddings": text["model_max_length"].as_u64().unwrap_or(1 << 20),
        "moe_enabled": false, "supports_flash_attention": false, "supports_paged_attention": false, "supports_sdpa": false
    }))
}

/// Una letra por capa: `s` local (ventana), `g` global.
pub fn layer_letters(text: &serde_json::Value) -> Result<String> {
    let layers = text["num_hidden_layers"].as_u64().context("falta num_hidden_layers")? as usize;
    let local: Vec<usize> = text["local_layer_ids"].as_array().context("falta local_layer_ids")?
        .iter().map(|v| v.as_u64().map(|v| v as usize).context("local_layer_ids")).collect::<Result<_>>()?;
    ensure!(local.iter().all(|&l| l < layers), "local_layer_ids nombra capas que no hay");
    Ok((0..layers).map(|i| if local.contains(&i) { 's' } else { 'g' }).collect())
}

/// Tensores de texto que tiene que haber. Por capa: 10 de la atención (q, k, v, o, puerta,
/// sumidero, sesgo relativo con su tabla y las dos escalas) y 7 más (`ln_attn_out`, las dos
/// convoluciones de capa, el enrutador con su sesgo y los dos de expertos); las locales, su norma de
/// entrada y la convolución de k y v (3); las globales, tres normas de entrada y la convolución
/// dinámica de k y v (7); las del bucle, 12 de compuertas; y las consultas del residuo (la capa 0
/// no lleva la de la atención). Fuera de las capas: embedding, cabeza, dos normas, la consulta
/// final y las de los mensajes.
pub fn expected_tensors(letters: &str, loop_layers: std::ops::Range<usize>) -> usize {
    let per = |i: usize, c: char| -> usize {
        let attn = if c == 's' { 3 } else { 7 };
        let msg = if loop_layers.contains(&i) { 12 } else { 0 };
        let res = if i == 0 { 1 } else { 2 };
        17 + attn + msg + res
    };
    6 + letters.chars().enumerate().map(|(i, c)| per(i, c)).sum::<usize>()
}

pub fn convert(o: &Options) -> Result<[u8; 16]> {
    ensure!(!o.out.exists(), "{} ya existe", o.out.display());
    let root: serde_json::Value = serde_json::from_slice(&std::fs::read(o.model.join("config.json"))?)?;
    ensure!(root["model_type"] == "inkling2_loop", "requiere un checkpoint de Inkling 2 (model_type inkling2_loop)");
    let text = &root["text_config"];
    let int = |key: &str| text[key].as_u64().map(|v| v as usize).with_context(|| format!("falta text_config.{key}"));
    let letters = layer_letters(text)?;
    let (hidden, vocab, unpadded) = (int("hidden_size")?, int("vocab_size")?, int("unpadded_vocab_size")?);
    let (experts, inter) = (int("n_routed_experts")?, int("intermediate_size")?);
    ensure!(unpadded <= vocab, "unpadded_vocab_size mayor que vocab_size");
    ensure!(int("n_shared_experts").unwrap_or(0) == 0, "el motor no lleva expertos compartidos en Inkling");
    ensure!(int("swa_num_attention_heads")? == int("num_attention_heads")? && int("swa_head_dim")? == int("head_dim")?
        && int("swa_num_key_value_heads")? == int("num_key_value_heads")?, "las capas locales con otras cabezas no se admiten");
    let lc = &text["loop_config"];
    let lint = |key: &str| lc[key].as_u64().map(|v| v as usize).with_context(|| format!("falta loop_config.{key}"));
    let (loop_start, loop_end, passes, gate_rank) = (lint("core_start")?, lint("core_end")?, lint("num_passes")?, lint("gate_rank")?);
    ensure!(lc["is_varloop"].as_bool() != Some(true), "el bucle de pasadas variables no se admite");
    ensure!(loop_start > 0 && loop_start < loop_end && loop_end <= letters.len() && passes >= 1, "loop_config no válido");
    let reader = SafetensorReader::from_folder(o.model)?;

    let mut items = Vec::new();
    let mut expert_layers = std::collections::BTreeSet::new();
    let mut messages = (None, None);
    let push = |items: &mut Vec<Item>, canonical: String, layer: i32, source: Source, shape: Vec<usize>, dtype: &'static str| {
        let logical_last = *shape.last().unwrap();
        let bytes = stored_bytes(dtype, shape.iter().map(|&d| d as u64).product());
        items.push(Item { canonical: format!("text.{canonical}"), layer, source, shape, logical_last, dtype, bytes });
    };
    let matrix = |level: &'static str, shape: &[usize]| -> Result<&'static str> {
        ensure!(level == "fp16" || shape.last().map_or(false, |c| c % 256 == 0), "{level} pide filas de un múltiplo de 256: {shape:?}");
        Ok(level)
    };
    for (name, info) in reader.iter_tensors() {
        if let Some((layer, _, _)) = expert_part(name) { expert_layers.insert(layer); continue; }
        match name {
            "model.llm.embed.weight" | "model.llm.unembed.weight" => {
                ensure!(info.shape == vec![vocab, hidden], "{name}: forma {:?}", info.shape);
                let head = name.ends_with("unembed.weight");
                let shape = vec![unpadded, hidden];
                let dtype = matrix(if head { o.levels.head } else { o.levels.emb }, &shape)?;
                push(&mut items, (if head { "lm_head.weight" } else { "token_embedding.weight" }).into(), -1,
                    Source::Rows(name.into(), unpadded), shape, dtype);
                continue;
            }
            "model.llm.middle_cycle_cross_pass_queries" => { messages.0 = Some(name.to_string()); continue; }
            "model.llm.middle_cycle_cross_pass_kv_queries" => { messages.1 = Some(name.to_string()); continue; }
            _ => {}
        }
        let Some((canonical, layer)) = map_tensor(name) else {
            ensure!(skipped(name), "{name}: tensor que esta conversión no conoce");
            continue;
        };
        ensure!(["BF16", "F16", "F32"].contains(&info.dtype.as_str()), "{name}: dtype {} no admitido", info.dtype);
        let conv = info.shape.len() == 3 && info.shape[1] == 1;
        let shape = if conv { vec![info.shape[0], info.shape[2]] } else { info.shape.clone() };
        let big = ["q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "attn.gate.weight"];
        let dtype = if big.iter().any(|b| canonical.ends_with(b)) { matrix(o.levels.attn, &shape)? }
            else if info.dtype == "F32" { "fp32" } else { "fp16" };
        push(&mut items, canonical, layer, Source::Plain(name.into()), shape, dtype);
    }
    // Las consultas de los mensajes, juntas.
    let loop_layers = loop_end - loop_start;
    if passes > 1 {
        let (Some(q), Some(kv)) = messages else { bail!("faltan las consultas de los mensajes del bucle") };
        for n in [&q, &kv] {
            ensure!(reader.tensor_info(n).unwrap().shape == vec![2 * loop_layers, hidden], "{n}: forma que no cuadra con el bucle");
        }
        push(&mut items, "loop.message_queries".into(), -1, Source::Messages(q, kv), vec![loop_layers, 4, hidden], "fp32");
    }
    // Los expertos de cada capa. Con `original`, NVFP4 (y su factor por experto, aparte en FP32) o MXFP8
    // tal como vienen.
    ensure!(expert_layers.iter().copied().eq(0..letters.len() as i32), "faltan los expertos de alguna capa");
    let mut factors = 0;
    for &layer in &expert_layers {
        for w13 in [true, false] {
            let e = Experts::open(&reader, layer, w13)?;
            let (rows, cols) = if w13 { (2 * inter, hidden) } else { (hidden, inter) };
            ensure!(e.experts == experts && e.rows == rows && e.cols == cols, "capa {layer}: expertos de forma {:?}",
                (e.experts, e.rows, e.cols));
            let dtype = match o.levels.experts {
                "original" if e.nvfp4 => "nvfp4",
                "original" if e.scale.is_some() && w13 && o.levels.mxfp8_gate_up != "original" => o.levels.mxfp8_gate_up,
                "original" if e.scale.is_some() => "mxfp8",
                "original" => bail!("capa {layer}: los expertos no vienen en NVFP4 ni MXFP8; usa experts=hq44 o fp16"),
                other => other,
            };
            // HQ44 va en superbloques de 256 (relleno a cero); NVFP4 y MXFP8, sin relleno.
            let physical = if ["fp16", "nvfp4", "mxfp8"].contains(&dtype) { cols } else { cols.div_ceil(256) * 256 };
            let part = if w13 { "gate_up" } else { "down" };
            let shape = vec![experts, rows, physical];
            let bytes = stored_bytes(dtype, (experts * rows * physical) as u64);
            items.push(Item { canonical: format!("text.layer{layer}.moe.experts.{part}.weight"), layer,
                source: Source::Experts(layer, w13), shape, logical_last: cols, dtype, bytes });
            if dtype == "nvfp4" {
                // Fuera de `.moe.experts.`: el motor no lo trata como un experto de la caché.
                items.push(Item { canonical: format!("text.layer{layer}.moe.expert_factors.{part}"), layer,
                    source: Source::ExpertFactor(layer, w13), shape: vec![experts], logical_last: experts, dtype: "fp32",
                    bytes: experts as u64 * 4 });
                factors += 1;
            }
        }
    }
    items.sort_by(|a, b| (a.layer, &a.canonical).cmp(&(b.layer, &b.canonical)));
    let expected = expected_tensors(&letters, loop_start..loop_end) + factors;
    ensure!(items.len() == expected, "{} tensores de texto y se esperaban {expected}", items.len());
    for (i, c) in letters.chars().enumerate() {
        let has = |s: &str| items.iter().any(|t| t.canonical == format!("text.layer{i}.{s}"));
        let ok = if c == 's' { has("ln_attn_in.weight") && has("attn.k_conv.weight") } else { has("ln_q_in.weight") && has("attn.k_conv.static") };
        ensure!(ok, "la capa {i} no trae los tensores de su tipo ({c})");
        ensure!(has("msg.q.down.weight") == (loop_start..loop_end).contains(&i), "la capa {i} no trae las compuertas que dice el bucle");
        ensure!(has("res.attn_query") == (i > 0) && has("res.mlp_query"), "la capa {i} no trae sus consultas del residuo");
    }

    let hints = text_hints(text, unpadded)?;
    let config = build_execution_hints_binary(&hints)?;
    let tokenizer = crate::htf::build_htf(o.model)?;
    ensure!(tokenizer.len() > 64, "falta el tokenizer");
    let template = std::fs::read(o.model.join("chat_template.jinja")).ok();
    let vision_config = &root["vision_config"];
    let vision = crate::inkling2_vision::plan(&reader, vision_config)?;
    let base_id = crate::base_id::compute(o.model)?;

    let mut layout = Vec::with_capacity(items.len());
    let mut end = 0u64;
    for t in &items { let at = align_up(end, crate::qwen35::TENSOR_ALIGN); layout.push(at); end = at + t.bytes; }
    let text_size = end;
    let mut hashes = Vec::with_capacity(items.len());
    let mut inexact = 0u64;
    let mut builder = Builder::create(o.out)?;
    let (text_at, _) = builder.payload(text_size, 4096, |w| {
        let mut written = 0u64;
        for (t, &at) in items.iter().zip(&layout) {
            w.write_all(&vec![0u8; (at - written) as usize])?;
            let mut hashing = Hashing { inner: &mut *w, state: xxhash_rust::xxh3::Xxh3::new(), written: 0 };
            let mut source = xxhash_rust::xxh3::Xxh3::new();
            let row = *t.shape.last().unwrap();
            match &t.source {
                Source::Plain(name) | Source::Rows(name, _) => {
                    let info = reader.tensor_info(name).unwrap();
                    let raw = reader.read_raw(name)?;
                    source.update(raw);
                    let width = if info.dtype == "F32" { 4 } else { 2 };
                    let rows = if let Source::Rows(_, r) = &t.source { *r } else { raw.len() / width / row };
                    // Por tandas de filas: el embedding entero en f32 pasa de 1,8 GB.
                    for start in (0..rows).step_by(8192) {
                        let end = rows.min(start + 8192);
                        let values = to_f32(&raw[start * row * width..end * row * width], &info.dtype)?;
                        inexact += write_values(&mut hashing, t.dtype, &values, row, &t.canonical)?;
                    }
                }
                Source::Messages(q, kv) => {
                    let (qr, kvr) = (reader.read_raw(q)?, reader.read_raw(kv)?);
                    source.update(qr);
                    source.update(kvr);
                    let (qv, kvv) = (to_f32(qr, &reader.tensor_info(q).unwrap().dtype)?, to_f32(kvr, &reader.tensor_info(kv).unwrap().dtype)?);
                    let mut values = Vec::with_capacity(qv.len() * 2);
                    for l in 0..loop_layers {
                        let at = |v: &[f32], i: usize| v[i * hidden..(i + 1) * hidden].to_vec();
                        values.extend(at(&qv, 2 * l));          // q
                        values.extend(at(&kvv, 2 * l));         // k
                        values.extend(at(&kvv, 2 * l + 1));     // v
                        values.extend(at(&qv, 2 * l + 1));      // mlp
                    }
                    inexact += write_values(&mut hashing, t.dtype, &values, row, &t.canonical)?;
                }
                Source::Experts(layer, w13) if t.dtype == "nvfp4" || t.dtype == "mxfp8" => {
                    let e = Experts::open(&reader, *layer, *w13)?;
                    source.update(e.weight);
                    if let Some(s) = e.scale { source.update(s); }
                    for x in 0..e.experts { hashing.write_all(&e.packed(x, *w13)?)?; }
                }
                Source::ExpertFactor(layer, w13) => {
                    let e = Experts::open(&reader, *layer, *w13)?;
                    let bytes: Vec<u8> = e.factor.iter().flat_map(|f| f.to_le_bytes()).collect();
                    source.update(&bytes);
                    hashing.write_all(&bytes)?;
                }
                Source::Experts(layer, w13) => {
                    let e = Experts::open(&reader, *layer, *w13)?;
                    source.update(e.weight);
                    if let Some(s) = e.scale { source.update(s); }
                    for x in 0..e.experts {
                        let mut values = e.expert(x)?;
                        if *w13 { values = deinterleave(&values, e.rows, e.cols); }
                        let values = pad_columns(values, e.cols, row);
                        inexact += write_values(&mut hashing, t.dtype, &values, row, &t.canonical)?;
                    }
                }
            }
            ensure!(hashing.written == t.bytes, "{}: {} bytes escritos, {} previstos", t.canonical, hashing.written, t.bytes);
            hashes.push((hashing.state.digest128().to_le_bytes(), source.digest()));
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
    // La torre de visión, en FP16 y en su componente.
    let mut vision_layout = Vec::with_capacity(vision.len());
    let mut vision_end = 0u64;
    for t in &vision { let at = align_up(vision_end, crate::qwen35::TENSOR_ALIGN); vision_layout.push(at); vision_end = at + t.bytes(); }
    let mut vision_hashes = Vec::with_capacity(vision.len());
    let (vision_at, _) = builder.payload(vision_end, 4096, |w| {
        let mut written = 0u64;
        for (t, &at) in vision.iter().zip(&vision_layout) {
            w.write_all(&vec![0u8; (at - written) as usize])?;
            let mut hashing = Hashing { inner: &mut *w, state: xxhash_rust::xxh3::Xxh3::new(), written: 0 };
            let (source, n) = crate::inkling2_vision::write(&mut hashing, &reader, t)?;
            inexact += n;
            ensure!(hashing.written == t.bytes(), "{}: {} bytes escritos, {} previstos", t.canonical, hashing.written, t.bytes());
            vision_hashes.push((hashing.state.digest128().to_le_bytes(), source));
            written = at + t.bytes();
        }
        Ok(())
    })?;

    let mut md = Metadata::default();
    let mut weight_bytes = 0;
    for (i, t) in items.iter().enumerate() {
        md.tensors.push(Tensor { name: t.canonical.clone(), component: 1, layer: t.layer, dtype: t.dtype.into(),
            shape: t.shape.iter().map(|&d| d as u64).collect(), logical_last: t.logical_last as u64,
            offset: text_at + layout[i], size: t.bytes,
            experts: if t.canonical.contains(".moe.experts.") { u32::try_from(t.shape[0])? } else { 0 }, hash: hashes[i].0,
            source: match &t.source { Source::Plain(n) | Source::Rows(n, _) => n.clone(), Source::Messages(q, _) => q.clone(),
                Source::Experts(l, w) => format!("model.llm.layers.{l}.mlp.experts.{}_weight", if *w { "w13" } else { "w2" }),
                Source::ExpertFactor(l, w) => format!("model.llm.layers.{l}.mlp.experts.{}_weight_amax", if *w { "w13" } else { "w2" }) },
            source_hash: hashes[i].1 });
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
    let mut vision_bytes = 0;
    for (i, t) in vision.iter().enumerate() {
        md.tensors.push(Tensor { name: t.canonical.clone(), component: 5, layer: t.layer, dtype: "fp16".into(),
            shape: t.shape.iter().map(|&d| d as u64).collect(), logical_last: *t.shape.last().unwrap() as u64,
            offset: vision_at + vision_layout[i], size: t.bytes(), experts: 0, hash: vision_hashes[i].0,
            source: t.sources[0].clone(), source_hash: vision_hashes[i].1 });
        vision_bytes += t.bytes();
    }
    let mut tower = component(5, kind::VISION, false, "visión Inkling 2", vision_at, vision_end, n, vision.len() as u32,
        vision_bytes, [0; 16]);
    tower.depends_on = Some(1);
    md.components.push(tower);
    let real = |key: &str| -> Result<Value> { Ok(Value::Real(text[key].as_f64().with_context(|| format!("falta {key}"))?)) };
    let whole = |v: usize| Value::Int(v as i64);
    let properties = vec![
        ("text_family", Value::Str("inkling2".into())),
        ("layer_types", Value::Str(letters.clone())),
        ("loop_start", whole(loop_start)), ("loop_end", whole(loop_end)), ("loop_passes", whole(passes)),
        ("loop_gate_rank", whole(gate_rank)),
        ("attn_res_block", whole(int("n_layers_per_attn_res_block")?)),
        ("sliding_window", whole(int("sliding_window_size")?)), ("rel_extent", whole(int("rel_extent")?)),
        ("rel_dim", whole(int("d_rel")?)), ("sconv_kernel", whole(int("sconv_kernel_size")?)),
        ("log_scaling_floor", whole(int("log_scaling_n_floor")?)), ("log_scaling_alpha", real("log_scaling_alpha")?),
        ("qk_clip", real("qk_l2_clip_threshold")?), ("rel_clip", real("rel_l2_clip_threshold")?),
        ("mlp_gate_softcap", real("mlp_gate_softcap")?), ("mlp_up_softcap", real("mlp_up_softcap")?),
        ("final_logit_softcapping", real("final_logit_softcapping")?), ("moe_route_scale", real("route_scale")?),
        ("moe_experts", whole(experts)), ("moe_top_k", whole(int("num_experts_per_tok")?)), ("moe_intermediate", whole(inter)),
    ];
    for (key, value) in properties { md.properties.push((3, Property { key: key.into(), value })); }
    for (key, value) in crate::inkling2_vision::properties(o.model, vision_config)? {
        md.properties.push((3, Property { key: key.into(), value }));
    }
    crate::sampling::push(&mut md, 3, o.model)?;
    for i in 0..md.components.len() { md.components[i].composite = md.composite(&md.components[i]); }

    let identity = md.identity();
    md.provenance.push(Step { kind: step::CONVERT, state: step::COMPLETE, tool: "hnf10 convert".into(),
        version: env!("CARGO_PKG_VERSION").into(), commit: o.commit.into(), input: [0; 16], output: identity,
        calibration: String::new(), touched: vec![], params: vec![
            Property { key: "family".into(), value: Value::Str("inkling2".into()) },
            Property { key: "profile".into(), value: Value::Str(o.levels.describe()) },
            Property { key: "experts".into(), value: Value::Str(if o.levels.experts == "original" {
                "NVFP4/MXFP8 as published, with a per-expert FP32 factor".into() } else { "dequantized from NVFP4/MXFP8".into() }) },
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
    fn names_of_a_local_and_a_global_layer() {
        let at = |n: &str| map_tensor(&format!("model.llm.{n}")).unwrap();
        assert_eq!(at("layers.3.attn.wq_du.weight"), ("layer3.attn.q_proj.weight".into(), 3));
        assert_eq!(at("layers.5.attn.k_sconv.static_w"), ("layer5.attn.k_conv.static".into(), 5));
        assert_eq!(at("layers.5.attn.v_sconv.weight_proj"), ("layer5.attn.v_conv.proj.weight".into(), 5));
        assert_eq!(at("layers.0.attn_sconv.weight"), ("layer0.attn_conv.weight".into(), 0));
        assert_eq!(at("layers.0.mlp_norm.weight"), ("layer0.ln_attn_out.weight".into(), 0));
        assert_eq!(at("layers.7.controllers.attn.gain_weight"), ("layer7.msg.q.gain.weight".into(), 7));
        assert_eq!(at("layers.7.controllers.mlp.down_weight"), ("layer7.msg.mlp.down.weight".into(), 7));
        // Las consultas de la atención van corridas una capa: la 0 no tiene.
        assert_eq!(at("attn_res.attn_queries.4"), ("layer5.res.attn_query".into(), 5));
        assert_eq!(at("attn_res.mlp_queries.4"), ("layer4.res.mlp_query".into(), 4));
        assert!(map_tensor("model.llm.layers.0.controllers.otra.down_weight").is_none());
        assert!(map_tensor("model.llm.layers.0.algo.weight").is_none());
        assert!(skipped("model.visual.proj_in.weight") && skipped("mtp.layers.0.x") && !skipped("model.llm.layers.0.algo.weight"));
        assert_eq!(expert_part("model.llm.layers.11.mlp.experts.w13_weight_amax"), Some((11, true, "_amax")));
        assert_eq!(expert_part("model.llm.layers.2.mlp.experts.w2_weight"), Some((2, false, "")));
    }

    #[test]
    fn fp8_and_fp4_values() {
        assert_eq!(e4m3(0x38), 1.0);
        assert_eq!(e4m3(0x7E), 448.0);
        assert_eq!(e4m3(0xB8), -1.0);
        assert_eq!(e4m3(0x01), 2f32.powi(-9));
        assert!(e4m3(0x7F).is_nan());
        // Un byte de NVFP4: el valor par en el nibble bajo.
        // Un bloque de 16 valores con escala 1 y factor 2.
        let codes = [0x9Au8, 0x07, 0, 0, 0, 0, 0, 0];     // -1.0, -0.5, 6.0, 0…
        let scale = [0x38u8];                    // 1.0
        let e = Experts { weight: &codes, dtype: "U8".into(), scale: Some(&scale), factor: vec![2.0], experts: 1, rows: 1, cols: 16, nvfp4: true };
        let v = e.expert(0).unwrap();
        assert_eq!(&v[..4], &[-2.0, -1.0, 12.0, 0.0]);
        assert!(v[4..].iter().all(|&x| x == 0.0));
    }

    #[test]
    fn gate_up_comes_out_of_its_interleaving() {
        // Filas g0, u0, g1, u1 → g0, g1, u0, u1.
        let v = vec![0., 0., 10., 10., 1., 1., 11., 11.];
        assert_eq!(deinterleave(&v, 4, 2), vec![0., 0., 1., 1., 10., 10., 11., 11.]);
        assert_eq!(pad_columns(vec![1., 2., 3., 4.], 2, 3), vec![1., 2., 0., 3., 4., 0.]);
    }

    #[test]
    fn original_experts_are_copied_byte_for_byte() {
        // NVFP4: 2 expertos de 4 filas (gate/up intercaladas) y 288 columnas (sin relleno).
        let (rows, cols) = (4usize, 288usize);
        let codes: Vec<u8> = (0..2 * rows * cols / 2).map(|i| (i % 251) as u8).collect();
        let scale: Vec<u8> = (0..2 * rows * cols / 16).map(|i| (i % 97) as u8 + 1).collect();
        let e = Experts { weight: &codes, dtype: "U8".into(), scale: Some(&scale), factor: vec![1.0, 2.0], experts: 2, rows, cols, nvfp4: true };
        let p = e.packed(1, true).unwrap();
        let row = cols / 2 + cols / 16;
        assert_eq!(p.len(), rows * row);
        // Fila 1 de la salida = segunda gate = fila 2 del original del experto 1.
        let (c, s) = ((rows + 2) * cols / 2, (rows + 2) * cols / 16);
        assert_eq!(&p[row..row + cols / 2], &codes[c..c + cols / 2]);
        assert_eq!(&p[row + cols / 2..2 * row], &scale[s..s + cols / 16]);
        // Fila 2 de la salida = primera up = fila 1 del original.
        let c = (rows + 1) * cols / 2;
        assert_eq!(&p[2 * row..2 * row + cols / 2], &codes[c..c + cols / 2]);
        // MXFP8, una fila de 288: los códigos y detrás sus 9 escalas.
        let (rows, cols) = (1usize, 288usize);
        let codes: Vec<u8> = (0..cols).map(|i| i as u8 | 1).collect();
        let scale: Vec<u8> = (0..cols / 32).map(|i| 120 + i as u8).collect();
        let e = Experts { weight: &codes, dtype: "F8_E4M3".into(), scale: Some(&scale), factor: vec![], experts: 1, rows, cols, nvfp4: false };
        let p = e.packed(0, false).unwrap();
        assert_eq!(p.len(), 288 + 9);
        assert_eq!(&p[..288], &codes[..]);
        assert_eq!(&p[288..], &scale[..]);
        assert_eq!(stored_bytes("nvfp4", 288), 162);
        assert_eq!(stored_bytes("mxfp8", 288), 297);
        assert_eq!(Levels::parse("todo=hq8,experts=original").unwrap().experts, "original");
        assert!(Levels::parse("todo=original").is_err());
        assert_eq!(Levels::parse("todo=hq8,experts=original,mxfp8_gate_up=hq52").unwrap().mxfp8_gate_up, "hq52");
        assert!(Levels::parse("experts=hq44,mxfp8_gate_up=hq52").is_err());
    }

    #[test]
    fn layer_letters_and_the_count() {
        let text = json!({"num_hidden_layers": 4, "local_layer_ids": [0, 1, 3]});
        assert_eq!(layer_letters(&text).unwrap(), "ssgs");
        // 6 fuera; capa 0: 17 + 3 + 1; 1 (bucle): 17 + 3 + 12 + 2; 2 (global, bucle): 17 + 7 + 12 + 2; 3: 17 + 3 + 2.
        assert_eq!(expected_tensors("ssgs", 1..3), 6 + 21 + 34 + 38 + 22);
        assert!(Levels::parse("experts=hq8").is_err());
        assert_eq!(Levels::parse("todo=hq8,experts=hq44").unwrap(),
            Levels { emb: "hq8", head: "hq8", attn: "hq8", experts: crate::hqs::v4::DTYPE, mxfp8_gate_up: "original" });
    }
}
