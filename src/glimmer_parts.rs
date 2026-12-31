//! Muse Glimmer 1.5: los formatos de sus pesos, la torre de visión y el borrador DFlash-2.
//!
//! | en el checkpoint | dtype | cómo queda |
//! |---|---|---|
//! | `weight_packed` + `weight_scale` + `weight_offset` (grupos de 256) | `fq4_g256` | todos los códigos del tensor y detrás, por fila y grupo, {escala, desplazamiento} FP16 |
//! | `weight_packed` + `weight_scale` + `weight_min` (grupos de 32) | `q4a_b32` | bloques {escala, mínimo, 16 bytes de códigos} |
//! | `weight` I8 + `weight_scale` (grupos de 32) | `q8_b32` | bloques {escala, 32 códigos}, el formato de siempre |
//! | BF16 | `fp16` | |
//!
//! En los de 4 bits, el nibble bajo es la columna par. `fq4_g256`: peso = (código + desplazamiento) · escala.
//! `q4a_b32`: peso = código · escala + mínimo.
use crate::metadata::Value;
use crate::qwen35::Hashing;
use crate::SafetensorReader;
use anyhow::{ensure, Context, Result};
use half::f16;
use rayon::prelude::*;
use std::io::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Packing { Fp16, Fq4, Q4a, Q8 }

impl Packing {
    pub fn dtype(self) -> &'static str {
        match self { Packing::Fp16 => "fp16", Packing::Fq4 => "fq4_g256", Packing::Q4a => "q4a_b32", Packing::Q8 => crate::hqs::b32::Q8_B32 }
    }
}

#[derive(Clone, Debug)]
pub struct Item {
    pub canonical: String,
    pub layer: i32,
    pub packing: Packing,
    /// Los códigos (o el tensor), la escala y el desplazamiento o el mínimo.
    pub sources: Vec<String>,
    pub shape: Vec<usize>,
}

impl Item {
    pub fn bytes(&self) -> u64 {
        crate::metadata::Metadata::bytes_for(self.packing.dtype(), self.shape.iter().map(|&d| d as u64).product()).expect("forma ya comprobada")
    }
}

const PIECES: [&str; 5] = [".weight_packed", ".weight_scale", ".weight_offset", ".weight_min", ".weight"];

/// El nombre del módulo: sin `.weight`, `.weight_packed`… Los demás (`.bias`, tablas) quedan enteros.
pub fn module_of(name: &str) -> &str {
    PIECES.iter().find_map(|p| name.strip_suffix(p)).unwrap_or(name)
}

/// Junta las piezas de cada peso. `map` da el nombre canónico y la capa, o None si no es de esta parte.
pub fn collect(reader: &SafetensorReader, map: impl Fn(&str) -> Result<Option<(String, i32)>>) -> Result<Vec<Item>> {
    let mut items = Vec::new();
    for (name, info) in reader.iter_tensors() {
        let Some((canonical, layer)) = map(name)? else { continue };
        let module = module_of(name);
        let has = |piece: &str| reader.tensor_info(&format!("{module}{piece}"));
        // Escalas, desplazamientos y mínimos van con sus códigos.
        if [".weight_scale", ".weight_offset", ".weight_min"].iter().any(|p| name.ends_with(p)) {
            ensure!(has(".weight_packed").is_some() || has(".weight").is_some_and(|w| w.dtype == "I8"), "{name}: sin los códigos a los que acompaña");
            continue;
        }
        let side = |piece: &str, group: usize, rows: usize, cols: usize| -> Result<String> {
            let side = format!("{module}{piece}");
            let i = reader.tensor_info(&side).with_context(|| format!("falta {side}"))?;
            ensure!(cols % group == 0 && i.dtype == "F16" && i.shape == [rows, cols / group], "{side}: {} {:?}", i.dtype, i.shape);
            Ok(side)
        };
        let (packing, shape, sources) = match info.dtype.as_str() {
            "U8" => {
                ensure!(name.ends_with(".weight_packed") && info.shape.len() == 2, "{name}: U8 que no son códigos de 4 bits");
                let (rows, cols) = (info.shape[0], info.shape[1] * 2);
                let (packing, second, group) = if has(".weight_offset").is_some() { (Packing::Fq4, ".weight_offset", 256) }
                    else { (Packing::Q4a, ".weight_min", 32) };
                (packing, vec![rows, cols], vec![name.to_string(), side(".weight_scale", group, rows, cols)?, side(second, group, rows, cols)?])
            }
            "I8" => {
                ensure!(name.ends_with(".weight") && info.shape.len() == 2, "{name}: I8 que no es una matriz");
                (Packing::Q8, info.shape.clone(), vec![name.to_string(), side(".weight_scale", 32, info.shape[0], info.shape[1])?])
            }
            "BF16" => {
                ensure!(has(".weight_scale").is_none(), "{name}: BF16 con escalas");
                (Packing::Fp16, info.shape.clone(), vec![name.to_string()])
            }
            other => anyhow::bail!("{name}: dtype {other} no admitido"),
        };
        items.push(Item { canonical, layer, packing, sources, shape });
    }
    Ok(items)
}

pub fn sort(items: &mut [Item]) { items.sort_by(|a, b| (a.layer, &a.canonical).cmp(&(b.layer, &b.canonical))); }

/// Las cabeceras de un tensor `fq4_g256`: {escala, desplazamiento} por fila y grupo.
fn interleave(a: &[u8], b: &[u8]) -> Vec<u8> {
    a.chunks_exact(2).zip(b.chunks_exact(2)).flat_map(|(a, b)| [a[0], a[1], b[0], b[1]]).collect()
}

/// Bloques de 32 pesos: sus cabeceras FP16 y detrás sus códigos.
fn blocks(heads: &[&[u8]], codes: &[u8], per_block: usize) -> Vec<u8> {
    let head = 2 * heads.len();
    let mut out = vec![0u8; codes.len() / per_block * (head + per_block)];
    out.par_chunks_exact_mut(head + per_block).enumerate().for_each(|(i, block)| {
        for (h, bytes) in heads.iter().enumerate() { block[2 * h..2 * h + 2].copy_from_slice(&bytes[2 * i..2 * i + 2]); }
        block[head..].copy_from_slice(&codes[i * per_block..(i + 1) * per_block]);
    });
    out
}

/// Escribe un tensor; devuelve el hash de lo leído y cuántos valores BF16 no caben exactos en FP16.
pub fn write(w: &mut Hashing, reader: &SafetensorReader, item: &Item) -> Result<(u64, u64)> {
    let raw: Vec<&[u8]> = item.sources.iter().map(|s| reader.read_raw(s)).collect::<Result<_>>()?;
    let mut source = xxhash_rust::xxh3::Xxh3::new();
    for r in &raw { source.update(r); }
    for (r, name) in raw.iter().zip(&item.sources).skip(1) {
        ensure!(r.chunks_exact(2).all(|c| f16::from_le_bytes([c[0], c[1]]).is_finite()), "{name}: valores no finitos");
    }
    let mut inexact = 0;
    match item.packing {
        Packing::Fq4 => { w.write_all(raw[0])?; w.write_all(&interleave(raw[1], raw[2]))?; }
        Packing::Q4a => w.write_all(&blocks(&raw[1..], raw[0], 16))?,
        Packing::Q8 => w.write_all(&blocks(&raw[1..], raw[0], 32))?,
        Packing::Fp16 => {
            let values = crate::inkling2::to_f32(raw[0], "BF16")?;
            let halves: Vec<f16> = values.par_iter().map(|&v| f16::from_f32(v)).collect();
            ensure!(halves.iter().all(|h| h.is_finite()), "{}: valor fuera de FP16", item.canonical);
            inexact = values.iter().zip(&halves).filter(|(v, h)| h.to_f32() != **v).count() as u64;
            w.write_all(&halves.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>())?;
        }
    }
    Ok((source.digest(), inexact))
}

/// Nombre canónico de un tensor de la torre, su adaptador o su proyección. `name` sin `.weight…`.
fn map_vision(module: &str) -> Option<(String, i32)> {
    let fixed = match module {
        "model.vision_tower.patch_embedder.patch_embedding" => "vision.embed.patch.weight",
        "model.vision_tower.patch_embedder.position_embedding_table" => "vision.embed.position",
        "model.vision_tower.ln_pre" => "vision.embed.ln_pre.weight", "model.vision_tower.ln_pre.bias" => "vision.embed.ln_pre.bias",
        "model.vision_tower.ln_post" => "vision.ln_post.weight", "model.vision_tower.ln_post.bias" => "vision.ln_post.bias",
        "model.vision_adapter.fc1" => "vision.merger.fc1.weight", "model.vision_adapter.fc2" => "vision.merger.fc2.weight",
        "model.vision_projection" => "vision.merger.proj.weight",
        _ => "",
    };
    if !fixed.is_empty() { return Some((fixed.into(), -1)); }
    let (layer, part) = module.strip_prefix("model.vision_tower.layers.")?.split_once('.')?;
    let layer: i32 = layer.parse().ok()?;
    let (part, piece) = part.strip_suffix(".bias").map_or((part, "weight"), |p| (p, "bias"));
    let part = match part {
        "norm1" => "ln1", "norm2" => "ln2",
        "attn.q_proj" | "attn.k_proj" | "attn.v_proj" | "attn.proj" | "mlp.fc1" | "mlp.fc2" => part,
        _ => return None,
    };
    Some((format!("vision.layer{layer}.{part}.{piece}"), layer))
}

pub fn vision_plan(reader: &SafetensorReader, root: &serde_json::Value) -> Result<Vec<Item>> {
    let depth = root["vision_config"]["num_hidden_layers"].as_u64().context("falta vision_config.num_hidden_layers")? as usize;
    let mut items = collect(reader, |name| {
        if !name.starts_with("model.vision_") { return Ok(None); }
        map_vision(module_of(name)).map(Some).with_context(|| format!("{name}: tensor de visión que esta conversión no conoce"))
    })?;
    // Por capa, seis matrices con su sesgo y dos normas con el suyo; fuera, nueve.
    ensure!(items.len() == 9 + 16 * depth, "{} tensores de visión y se esperaban {}", items.len(), 9 + 16 * depth);
    sort(&mut items);
    Ok(items)
}

/// Cómo se prepara una imagen y cómo la recorre la torre. Los detalles, en docs/HNFV10.md §29.
pub fn vision_properties(root: &serde_json::Value, processor: &serde_json::Value, special: &dyn Fn(&str) -> Result<i64>)
    -> Result<Vec<(&'static str, Value)>> {
    let v = &root["vision_config"];
    let int = |from: &serde_json::Value, key: &str| -> Result<Value> { Ok(Value::Int(from[key].as_i64().with_context(|| format!("falta {key}"))?)) };
    let types = v["layer_types"].as_array().context("falta vision_config.layer_types")?.iter()
        .map(|t| match t.as_str() { Some("window_attention") => Ok('w'), Some("full_attention") => Ok('g'), _ => anyhow::bail!("tipo de capa de visión {t}") })
        .collect::<Result<String>>()?;
    ensure!(Some(types.len() as u64) == v["num_hidden_layers"].as_u64(), "vision_config.layer_types no nombra todas las capas");
    ensure!(v["pos_emb_height"] == v["pos_emb_width"] && v["hidden_act"] == "gelu" && root["projector_hidden_act"] == "gelu",
        "una torre de visión que esta conversión no conoce");
    let (image, video) = (&processor["image_processor"], &processor["video_processor"]);
    for p in [image, video] {
        ensure!(["image_mean", "image_std"].iter().all(|k| p[*k] == serde_json::json!([0.5, 0.5, 0.5])) && p["resample"] == 1
            && p["patch_size"] == v["patch_size"] && p["merge_size"] == v["merge_size"], "processor_config.json con otra preparación de la imagen");
    }
    for (key, mark) in [("image_token_id", "<|patch|>"), ("video_token_id", "<|video|>")] {
        ensure!(root[key].as_i64() == Some(special(mark)?), "{key} no es {mark}");
    }
    let token = |mark: &str| -> Result<Value> { Ok(Value::Int(special(mark)?)) };
    Ok(vec![
        ("vision_family", Value::Str("muse_glimmer".into())),
        ("vision_depth", int(v, "num_hidden_layers")?), ("vision_hidden", int(v, "hidden_size")?), ("vision_heads", int(v, "num_attention_heads")?),
        ("vision_intermediate", int(v, "intermediate_size")?), ("vision_layer_types", Value::Str(types)),
        ("vision_patch", int(v, "patch_size")?), ("vision_temporal_patch", int(v, "patch_temporal")?), ("vision_merge", int(v, "merge_size")?),
        // La rejilla de la posición aprendida; también el lado de la ventana de las capas `w`, en parches.
        ("vision_grid", int(v, "pos_emb_height")?),
        ("vision_projection", int(root, "projector_hidden_size")?), ("vision_out_hidden", int(&root["text_config"], "hidden_size")?),
        ("vision_norm_eps", Value::Real(v["layer_norm_eps"].as_f64().context("falta vision_config.layer_norm_eps")?)),
        ("vision_rope_theta", Value::Real(v["rope_parameters"]["rope_theta"].as_f64().context("falta vision_config.rope_theta")?)),
        // Las posiciones del RoPE empiezan en 1, con la columna primero.
        ("vision_rope_offset", Value::Int(1)),
        // Lo que sale del proyector pasa por una RMSNorm sin pesos (la eps del texto).
        ("vision_output_norm", Value::Str("rms_unscaled".into())),
        ("vision_resample", Value::Str("lanczos".into())), ("vision_mean", Value::Real(0.5)), ("vision_std", Value::Real(0.5)),
        ("vision_max_image_tokens", int(image, "max_image_tokens")?), ("vision_max_frame_tokens", int(video, "max_video_frame_tokens")?),
        ("vision_video_fps", Value::Real(video["fps"].as_f64().context("falta video_processor.fps")?)),
        ("vision_video_max_frames", int(video, "num_frames")?),
        ("image_token_id", token("<|patch|>")?), ("image_start_token_id", token("<|image_start|>")?), ("image_end_token_id", token("<|image_end|>")?),
        ("video_token_id", token("<|video|>")?), ("video_start_token_id", token("<|vid_start|>")?), ("video_end_token_id", token("<|vid_end|>")?),
        ("video_separator_token_id", token("<|vid_frame_separator|>")?),
    ])
}

fn map_draft(module: &str) -> Option<(String, i32)> {
    let fixed = match module {
        "fc" => "draft.context_proj.weight", "hidden_norm" => "draft.context_norm.weight", "norm" => "draft.final_norm.weight",
        "candidate_selector.hidden_projection" => "draft.selector.hidden_proj.weight",
        "candidate_selector.predecessor_codebook" => "draft.selector.predecessor",
        "candidate_selector.successor_codebook" => "draft.selector.successor",
        _ => "",
    };
    if !fixed.is_empty() { return Some((fixed.into(), -1)); }
    let (layer, part) = module.strip_prefix("layers.")?.split_once('.')?;
    let layer: i32 = layer.parse().ok()?;
    let part = match part {
        "self_attn.q_proj" => "attn.q_proj.weight", "self_attn.k_proj" => "attn.k_proj.weight", "self_attn.v_proj" => "attn.v_proj.weight",
        "self_attn.o_proj" => "attn.o_proj.weight", "self_attn.q_norm" => "attn.q_norm.weight", "self_attn.k_norm" => "attn.k_norm.weight",
        "mlp.gate_proj" => "mlp.gate.weight", "mlp.up_proj" => "mlp.up.weight", "mlp.down_proj" => "mlp.down.weight",
        "input_layernorm" => "ln_attn_in.weight", "post_attention_layernorm" => "ln_attn_out.weight",
        "attention_conv.base_kernel" => "attn_conv.base", "attention_conv.kernel_projection" => "attn_conv.proj.weight",
        "mlp_conv.base_kernel" => "mlp_conv.base", "mlp_conv.kernel_projection" => "mlp_conv.proj.weight",
        _ => return None,
    };
    Some((format!("draft.layer{layer}.{part}"), layer))
}

pub fn draft_plan(reader: &SafetensorReader, config: &serde_json::Value, text: &serde_json::Value) -> Result<Vec<Item>> {
    ensure!(config["architectures"][0] == "DFlash2DraftModel", "el borrador no es un DFlash-2");
    // Comparte el embebido y la cabeza del modelo: tienen que ser del mismo.
    ensure!(config["hidden_size"] == text["hidden_size"] && config["vocab_size"] == text["vocab_size"]
        && config["num_target_layers"] == text["num_hidden_layers"], "el borrador no es de este modelo");
    let layers = config["num_hidden_layers"].as_u64().context("falta num_hidden_layers en el borrador")? as usize;
    let mut items = collect(reader, |name| {
        map_draft(module_of(name)).map(Some).with_context(|| format!("{name}: tensor del borrador que esta conversión no conoce"))
    })?;
    ensure!(items.len() == 6 + 15 * layers, "{} tensores del borrador y se esperaban {}", items.len(), 6 + 15 * layers);
    let hidden = text["hidden_size"].as_u64().context("falta hidden_size")? as usize;
    let targets = config["dflash_config"]["target_layer_ids"].as_array().context("falta target_layer_ids")?.len();
    let fc = items.iter().find(|t| t.canonical == "draft.context_proj.weight").context("falta fc")?;
    ensure!(fc.shape == [hidden, targets * hidden], "fc de forma {:?} con {targets} capas del modelo", fc.shape);
    sort(&mut items);
    Ok(items)
}

pub fn draft_properties(config: &serde_json::Value) -> Result<Vec<(&'static str, Value)>> {
    let d = &config["dflash_config"];
    let int = |from: &serde_json::Value, key: &str| -> Result<Value> { Ok(Value::Int(from[key].as_i64().with_context(|| format!("falta {key} en el borrador"))?)) };
    let targets = d["target_layer_ids"].as_array().context("falta target_layer_ids")?.iter()
        .map(|v| v.as_u64().map(|v| v.to_string()).context("target_layer_ids")).collect::<Result<Vec<_>>>()?.join(",");
    ensure!(config["layer_types"].as_array().is_some_and(|l| l.iter().all(|t| t == "sliding_attention")), "se esperaban todas las capas del borrador con ventana");
    Ok(vec![
        ("draft_family", Value::Str("dflash2".into())),
        ("draft_layers", int(config, "num_hidden_layers")?), ("draft_heads", int(config, "num_attention_heads")?),
        ("draft_kv_heads", int(config, "num_key_value_heads")?), ("draft_head_dim", int(config, "head_dim")?),
        ("draft_intermediate", int(config, "intermediate_size")?), ("draft_sliding_window", int(config, "sliding_window")?),
        ("draft_norm_eps", Value::Real(config["rms_norm_eps"].as_f64().context("falta rms_norm_eps en el borrador")?)),
        ("draft_rope_theta", Value::Real(config["rope_parameters"]["rope_theta"].as_f64().context("falta rope_theta en el borrador")?)),
        // El bloque incluye el último token aceptado: propone draft_block - 1.
        ("draft_block", int(d, "block_size")?), ("draft_mask_token_id", int(d, "mask_token_id")?),
        ("draft_target_layers", Value::Str(targets)),
        ("draft_conv_taps", int(d, "conv_kernel_size")?), ("draft_conv_group", int(d, "conv_group_size")?),
        ("draft_selector_rank", int(d, "selector_rank")?), ("draft_selector_top_k", int(d, "selector_top_k")?),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        let vision = |n: &str| map_vision(module_of(n));
        assert_eq!(vision("model.vision_tower.layers.3.attn.q_proj.weight_min"), Some(("vision.layer3.attn.q_proj.weight".into(), 3)));
        assert_eq!(vision("model.vision_tower.layers.3.attn.proj.bias"), Some(("vision.layer3.attn.proj.bias".into(), 3)));
        assert_eq!(vision("model.vision_tower.layers.3.norm2.weight"), Some(("vision.layer3.ln2.weight".into(), 3)));
        assert_eq!(vision("model.vision_projection.weight").unwrap().0, "vision.merger.proj.weight");
        assert_eq!(vision("model.vision_tower.layers.3.otra.weight"), None);
        let draft = |n: &str| map_draft(module_of(n));
        assert_eq!(draft("layers.4.mlp_conv.base_kernel"), Some(("draft.layer4.mlp_conv.base".into(), 4)));
        assert_eq!(draft("fc.weight_packed").unwrap().0, "draft.context_proj.weight");
        assert_eq!(draft("candidate_selector.successor_codebook").unwrap().0, "draft.selector.successor");
        assert_eq!(draft("layers.4.otra.weight"), None);
    }

    /// Un safetensors con un peso de cada formato: los códigos quedan intactos y cada cabecera en su sitio.
    #[test]
    fn codes_and_headers_are_copied() {
        let dir = std::env::temp_dir().join(format!("hnf10-glimmer-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let half = |v: Vec<f32>| -> Vec<u8> { v.iter().flat_map(|&x| f16::from_f32(x).to_le_bytes()).collect() };
        let ramp = |n: usize| -> Vec<u8> { (0..n).map(|i| (i * 7 % 251) as u8).collect() };
        let data: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            ("a.weight_packed", "U8", vec![2, 256], ramp(512)), ("a.weight_scale", "F16", vec![2, 2], half(vec![1., 2., 3., 4.])),
            ("a.weight_offset", "F16", vec![2, 2], half(vec![-5., -6., -7., -8.])),
            ("b.weight_packed", "U8", vec![1, 32], ramp(32)), ("b.weight_scale", "F16", vec![1, 2], half(vec![1., 2.])),
            ("b.weight_min", "F16", vec![1, 2], half(vec![-3., -4.])),
            ("c.weight", "I8", vec![1, 64], ramp(64)), ("c.weight_scale", "F16", vec![1, 2], half(vec![0.5, 0.25])),
            ("d.weight", "BF16", vec![2], vec![0x80, 0x3F, 0x00, 0x40])];
        let (mut header, mut bytes) = (serde_json::Map::new(), Vec::new());
        for (name, dtype, shape, raw) in &data {
            header.insert(name.to_string(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [bytes.len(), bytes.len() + raw.len()]}));
            bytes.extend(raw);
        }
        let json = serde_json::to_vec(&header).unwrap();
        std::fs::write(dir.join("model.safetensors"), [&(json.len() as u64).to_le_bytes()[..], &json, &bytes].concat()).unwrap();
        let reader = SafetensorReader::from_folder(&dir).unwrap();
        let items = collect(&reader, |n| Ok(Some((module_of(n).to_string(), -1)))).unwrap();
        assert_eq!(items.len(), 4);
        let out = |name: &str| {
            let item = items.iter().find(|t| t.canonical == name).unwrap();
            let mut buf = Vec::new();
            let mut w = Hashing { inner: &mut buf, state: xxhash_rust::xxh3::Xxh3::new(), written: 0 };
            write(&mut w, &reader, item).unwrap();
            assert_eq!(buf.len() as u64, item.bytes());
            (item.packing, item.shape.clone(), buf)
        };
        let (packing, shape, a) = out("a");
        assert_eq!((packing, shape), (Packing::Fq4, vec![2, 512]));
        assert_eq!(&a[..512], &ramp(512)[..]);
        assert_eq!(&a[512..], &half(vec![1., -5., 2., -6., 3., -7., 4., -8.])[..]);
        let (packing, shape, b) = out("b");
        assert_eq!((packing, shape), (Packing::Q4a, vec![1, 64]));
        assert_eq!(&b[20..24], &half(vec![2., -4.])[..]);
        assert_eq!(&b[24..40], &ramp(32)[16..]);
        let (packing, _, c) = out("c");
        assert_eq!(packing, Packing::Q8);
        let values = crate::hqs::b32::dequantize(crate::hqs::b32::Q8_B32, &c);
        assert_eq!(values[33], ramp(64)[33] as i8 as f32 * 0.25);
        assert_eq!(out("d").2, half(vec![1., 2.]));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
