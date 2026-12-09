//! La torre de visión de Inkling 2 (`model.visual.*`, `models/inkling2/modeling_inkling2.py` de
//! transformers): un ViT de 23 capas con CLS, posición aprendida 32×32 interpolada, RoPE axial 2D,
//! layer scale y un proyector de dos lineales sin sesgo. Va en FP16 (el checkpoint la trae en BF16) en
//! un componente VISION propio, como en Qwen3.5.
//!
//! | checkpoint (`model.visual.`) | canónico | |
//! |---|---|---|
//! | `backbone.embeddings.patch_embedding.weight` `[1024, 1200]` | `vision.embed.patch.weight` | parche (fila, columna, canal) |
//! | `backbone.embeddings.position_embedding` `[1024, 1024]` | `vision.embed.position` | rejilla 32×32 por filas |
//! | `backbone.embeddings.class_embedding`, `cls_position_embedding` | `vision.embed.class`, `vision.embed.class_position` | |
//! | `backbone.ln_pre.{weight,bias}` | `vision.embed.ln_pre.{weight,bias}` | |
//! | `backbone.layers.N.ln_1`, `ln_2` | `vision.layerN.ln1`, `ln2` | con sesgo |
//! | `backbone.layers.N.ls_1.gamma`, `ls_2.gamma` | `vision.layerN.ls1`, `ls2` | layer scale |
//! | `backbone.layers.N.self_attn.{q,k,v}_proj` | `vision.layerN.attn.qkv` `[3·1024, 1024]` | juntas: q, k y v seguidas |
//! | `backbone.layers.N.self_attn.out_proj` | `vision.layerN.attn.proj` | |
//! | `backbone.layers.N.mlp.c_fc`, `c_proj` | `vision.layerN.mlp.fc1`, `fc2` | |
//! | `proj_in.weight`, `proj_out.weight` | `vision.merger.proj_in.weight`, `vision.merger.proj_out.weight` | sin sesgo |
use crate::metadata::Value;
use crate::qwen35::Hashing;
use crate::SafetensorReader;
use anyhow::{ensure, Context, Result};
use half::f16;
use rayon::prelude::*;
use std::io::Write;
use std::path::Path;

pub struct Item {
    pub canonical: String,
    pub layer: i32,
    /// Una fuente, o tres (q, k y v) que se juntan por filas.
    pub sources: Vec<String>,
    pub shape: Vec<usize>,
}

impl Item {
    pub fn bytes(&self) -> u64 { self.shape.iter().map(|&d| d as u64).product::<u64>() * 2 }
}

const BACKBONE: &str = "model.visual.backbone.";

/// Nombre canónico de un tensor de la torre que se copia tal cual (sin q, k, v), con su capa.
fn map_plain(name: &str) -> Option<(String, i32)> {
    let fixed = [
        ("model.visual.backbone.embeddings.patch_embedding.weight", "vision.embed.patch.weight"),
        ("model.visual.backbone.embeddings.position_embedding", "vision.embed.position"),
        ("model.visual.backbone.embeddings.class_embedding", "vision.embed.class"),
        ("model.visual.backbone.embeddings.cls_position_embedding", "vision.embed.class_position"),
        ("model.visual.backbone.ln_pre.weight", "vision.embed.ln_pre.weight"),
        ("model.visual.backbone.ln_pre.bias", "vision.embed.ln_pre.bias"),
        ("model.visual.proj_in.weight", "vision.merger.proj_in.weight"),
        ("model.visual.proj_out.weight", "vision.merger.proj_out.weight"),
    ];
    if let Some((_, c)) = fixed.iter().find(|(o, _)| *o == name) { return Some((c.to_string(), -1)); }
    let rest = name.strip_prefix(BACKBONE)?.strip_prefix("layers.")?;
    let (layer, part) = rest.split_once('.')?;
    let layer: i32 = layer.parse().ok()?;
    let canonical = match part {
        "ln_1.weight" => "ln1.weight", "ln_1.bias" => "ln1.bias", "ln_2.weight" => "ln2.weight", "ln_2.bias" => "ln2.bias",
        "ls_1.gamma" => "ls1", "ls_2.gamma" => "ls2",
        "self_attn.out_proj.weight" => "attn.proj.weight", "self_attn.out_proj.bias" => "attn.proj.bias",
        "mlp.c_fc.weight" => "mlp.fc1.weight", "mlp.c_fc.bias" => "mlp.fc1.bias",
        "mlp.c_proj.weight" => "mlp.fc2.weight", "mlp.c_proj.bias" => "mlp.fc2.bias",
        _ => return None,
    };
    Some((format!("vision.layer{layer}.{canonical}"), layer))
}

/// Las piezas de la torre, en el orden en que se escriben, comprobando que no sobra ni falta nada.
pub fn plan(reader: &SafetensorReader, vision: &serde_json::Value) -> Result<Vec<Item>> {
    let int = |key: &str| vision[key].as_u64().map(|v| v as usize).with_context(|| format!("falta vision_config.{key}"));
    let (hidden, depth) = (int("hidden_size")?, int("num_hidden_layers")?);
    let mut items = Vec::new();
    let mut used = 0usize;
    for (name, info) in reader.iter_tensors() {
        if !name.starts_with("model.visual.") { continue; }
        ensure!(["BF16", "F16", "F32"].contains(&info.dtype.as_str()), "{name}: dtype {} no admitido", info.dtype);
        if name.contains(".self_attn.q_proj.") || name.contains(".self_attn.k_proj.") || name.contains(".self_attn.v_proj.") {
            used += 1;
            continue;
        }
        let (canonical, layer) = map_plain(name).with_context(|| format!("{name}: tensor de visión que esta conversión no conoce"))?;
        items.push(Item { canonical, layer, sources: vec![name.to_string()], shape: info.shape.clone() });
        used += 1;
    }
    for layer in 0..depth {
        for part in ["weight", "bias"] {
            let sources: Vec<String> = ["q", "k", "v"].iter()
                .map(|w| format!("{BACKBONE}layers.{layer}.self_attn.{w}_proj.{part}")).collect();
            for s in &sources { ensure!(reader.tensor_info(s).is_some(), "falta {s}"); }
            let shape = if part == "weight" { vec![3 * hidden, hidden] } else { vec![3 * hidden] };
            items.push(Item { canonical: format!("vision.layer{layer}.attn.qkv.{part}"), layer: layer as i32, sources, shape });
        }
    }
    ensure!(used == 8 + 18 * depth, "{used} tensores de visión en el checkpoint y se esperaban {}", 8 + 18 * depth);
    ensure!(items.len() == 8 + 14 * depth, "{} tensores de visión y se esperaban {}", items.len(), 8 + 14 * depth);
    items.sort_by(|a, b| (a.layer, &a.canonical).cmp(&(b.layer, &b.canonical)));
    Ok(items)
}

/// Escribe una pieza en FP16; devuelve el hash de lo leído y cuántos valores no caben exactos.
pub fn write(w: &mut Hashing, reader: &SafetensorReader, item: &Item) -> Result<(u64, u64)> {
    let mut values = Vec::new();
    let mut source = xxhash_rust::xxh3::Xxh3::new();
    for name in &item.sources {
        let info = reader.tensor_info(name).unwrap();
        let raw = reader.read_raw(name)?;
        source.update(raw);
        values.extend(crate::inkling2::to_f32(raw, &info.dtype)?);
    }
    ensure!(values.len() as u64 * 2 == item.bytes(), "{}: {} valores y la forma pide {:?}", item.canonical, values.len(), item.shape);
    let halves: Vec<f16> = values.par_iter().map(|&v| f16::from_f32(v)).collect();
    ensure!(halves.iter().all(|h| h.is_finite()), "{}: valor fuera de FP16", item.canonical);
    let inexact = values.iter().zip(&halves).filter(|(v, h)| h.to_f32() != **v).count() as u64;
    w.write_all(&halves.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>())?;
    Ok((source.digest(), inexact))
}

/// El id de un token especial del tokenizer.json (sus `added_tokens`).
fn special_id(model: &Path, content: &str) -> Result<i64> {
    let tokenizer: serde_json::Value = serde_json::from_slice(&std::fs::read(model.join("tokenizer.json"))?)?;
    tokenizer["added_tokens"].as_array().context("tokenizer.json sin added_tokens")?.iter()
        .find(|t| t["content"] == content).and_then(|t| t["id"].as_i64())
        .with_context(|| format!("el tokenizer no trae {content}"))
}

/// Las propiedades que lee el motor (`vision_*` y los tokens de la imagen). El marcador de imagen se
/// repite una vez por cada bloque de 2×2 parches (40×40 px).
pub fn properties(model: &Path, vision: &serde_json::Value) -> Result<Vec<(&'static str, Value)>> {
    let int = |key: &str| -> Result<Value> {
        Ok(Value::Int(vision[key].as_i64().with_context(|| format!("falta vision_config.{key}"))?))
    };
    let hidden = vision["hidden_size"].as_f64().context("falta vision_config.hidden_size")?;
    let ratio = vision["mlp_ratio"].as_f64().context("falta vision_config.mlp_ratio")?;
    ensure!(vision["projector_bias"] == false, "el proyector con sesgo no se admite");
    Ok(vec![
        ("vision_family", Value::Str("inkling2".into())),
        ("vision_depth", int("num_hidden_layers")?),
        ("vision_hidden", int("hidden_size")?),
        ("vision_heads", int("num_attention_heads")?),
        ("vision_intermediate", Value::Int((hidden * ratio) as i64)),
        ("vision_patch", int("native_patch_size")?),
        ("vision_merge", int("adapter_merge_size")?),
        ("vision_grid", int("posemb_grid_size")?),
        ("vision_projection", int("projection_hidden_dim")?),
        ("vision_out_hidden", int("text_hidden_size")?),
        ("vision_norm_eps", Value::Real(vision["layer_norm_eps"].as_f64().context("falta vision_config.layer_norm_eps")?)),
        ("vision_rope_theta", Value::Real(10000.0)),
        ("image_token_id", Value::Int(special_id(model, "<|unused_200054|>")?)),
        ("image_start_token_id", Value::Int(special_id(model, "<|content_image|>")?)),
        ("image_end_token_id", Value::Int(special_id(model, "<|end_message|>")?)),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_names() {
        assert_eq!(map_plain("model.visual.backbone.layers.7.ls_2.gamma"), Some(("vision.layer7.ls2".into(), 7)));
        assert_eq!(map_plain("model.visual.backbone.layers.0.mlp.c_proj.bias"), Some(("vision.layer0.mlp.fc2.bias".into(), 0)));
        assert_eq!(map_plain("model.visual.proj_out.weight"), Some(("vision.merger.proj_out.weight".into(), -1)));
        assert_eq!(map_plain("model.visual.backbone.layers.3.self_attn.q_proj.weight"), None);
    }
}
