//! Las LoRA de pocos pasos de Wan 2.2, que se funden en los pesos al convertir.
//!
//! Las de texto a vídeo solo traen `lora_up`/`lora_down` de las diez lineales de cada bloque. Las de imagen a
//! vídeo tocan todo el DiT y llevan además diferencias directas: `diff` (un peso: normas, `patch_embedding`,
//! `head.head`), `diff_b` (un sesgo) y `diff_m` (una tabla de modulación). Los nombres son los del repositorio original
//! de Wan, con `diffusion_model.` delante. Todo se suma: `W + alpha/rango · up·down + diff`.
use crate::qimage2512::fused;
use crate::SafetensorReader;
use anyhow::{ensure, Context, Result};
use std::collections::HashSet;

/// El módulo en la LoRA de un tensor de diffusers y qué es de él: `weight`, `bias` o `modulation`.
pub fn original(name: &str) -> Option<(String, &'static str)> {
    if name == "scale_shift_table" { return Some(("diffusion_model.head".into(), "modulation")); }
    if let Some(index) = name.strip_prefix("blocks.").and_then(|r| r.strip_suffix(".scale_shift_table")) {
        return Some((format!("diffusion_model.blocks.{index}"), "modulation"));
    }
    let (module, kind) = name.rsplit_once('.')?;
    let kind = match kind { "weight" => "weight", "bias" => "bias", _ => return None };
    let outside = match module {
        "patch_embedding" => Some("patch_embedding"),
        "condition_embedder.text_embedder.linear_1" => Some("text_embedding.0"),
        "condition_embedder.text_embedder.linear_2" => Some("text_embedding.2"),
        "condition_embedder.time_embedder.linear_1" => Some("time_embedding.0"),
        "condition_embedder.time_embedder.linear_2" => Some("time_embedding.2"),
        "condition_embedder.time_proj" => Some("time_projection.1"),
        "proj_out" => Some("head.head"),
        _ => None,
    };
    if let Some(m) = outside { return Some((format!("diffusion_model.{m}"), kind)); }
    let (index, module) = module.strip_prefix("blocks.")?.split_once('.')?;
    let part = match module {
        "attn1.to_q" => "self_attn.q", "attn1.to_k" => "self_attn.k", "attn1.to_v" => "self_attn.v", "attn1.to_out.0" => "self_attn.o",
        "attn1.norm_q" => "self_attn.norm_q", "attn1.norm_k" => "self_attn.norm_k",
        "attn2.to_q" => "cross_attn.q", "attn2.to_k" => "cross_attn.k", "attn2.to_v" => "cross_attn.v", "attn2.to_out.0" => "cross_attn.o",
        "attn2.norm_q" => "cross_attn.norm_q", "attn2.norm_k" => "cross_attn.norm_k",
        "norm2" => "norm3", "ffn.net.0.proj" => "ffn.0", "ffn.net.2" => "ffn.2",
        _ => return None,
    };
    Some((format!("diffusion_model.blocks.{index}.{part}"), kind))
}

/// Los tensores de la LoRA que tocan `name`; vacío si no lo toca.
pub fn parts(lora: &SafetensorReader, name: &str) -> Vec<String> {
    let Some((module, kind)) = original(name) else { return Vec::new() };
    let mut names = match kind {
        "weight" => vec![format!("{module}.lora_down.weight"), format!("{module}.lora_up.weight"), format!("{module}.alpha"), format!("{module}.diff")],
        "bias" => vec![format!("{module}.diff_b")],
        _ => vec![format!("{module}.diff_m")],
    };
    names.retain(|n| lora.tensor_info(n).is_some());
    names
}

/// `name` en FP32 con todo lo que la LoRA le suma.
pub fn read(reader: &SafetensorReader, lora: &SafetensorReader, name: &str) -> Result<Vec<f32>> {
    let parts = parts(lora, name);
    let mut w = if parts.iter().any(|p| p.ends_with(".lora_down.weight")) {
        fused(reader, lora, name, &original(name).context("sin nombre en la LoRA")?.0)?
    } else {
        reader.read(name)?
    };
    for part in parts.iter().filter(|p| p.ends_with(".diff") || p.ends_with(".diff_b") || p.ends_with(".diff_m")) {
        let diff = lora.read(part)?;
        ensure!(diff.len() == w.len(), "{part}: {} valores y {name} tiene {}", diff.len(), w.len());
        for (a, b) in w.iter_mut().zip(&diff) { *a += b; }
    }
    Ok(w)
}

/// Los tensores de la LoRA que no toca ninguno de `names`. Los de la atención sobre una imagen por CLIP (Wan
/// 2.1; el 2.2 no la tiene) no cuentan, ni los de los bloques que `dropped` descarta.
pub fn unused(lora: &SafetensorReader, names: &[&str], dropped: impl Fn(&str) -> bool) -> Vec<String> {
    let used: HashSet<String> = names.iter().flat_map(|n| parts(lora, n)).collect();
    lora.iter_tensors().map(|(n, _)| n).filter(|n| !used.contains(*n) && !n.contains("_img.") && !n.contains(".img_emb."))
        .filter(|n| !dropped(n.strip_prefix("diffusion_model.").unwrap_or(n))).map(str::to_string).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_of_the_lora() {
        let of = |n: &str| original(n).map(|(m, k)| format!("{m}|{k}"));
        assert_eq!(of("blocks.7.ffn.net.0.proj.weight").unwrap(), "diffusion_model.blocks.7.ffn.0|weight");
        assert_eq!(of("blocks.7.attn1.to_out.0.bias").unwrap(), "diffusion_model.blocks.7.self_attn.o|bias");
        // La norma con pesos es la segunda en diffusers y la tercera en el original.
        assert_eq!(of("blocks.7.norm2.weight").unwrap(), "diffusion_model.blocks.7.norm3|weight");
        assert_eq!(of("blocks.7.scale_shift_table").unwrap(), "diffusion_model.blocks.7|modulation");
        assert_eq!(of("scale_shift_table").unwrap(), "diffusion_model.head|modulation");
        assert_eq!(of("condition_embedder.time_proj.weight").unwrap(), "diffusion_model.time_projection.1|weight");
        assert_eq!(of("proj_out.bias").unwrap(), "diffusion_model.head.head|bias");
        assert!(of("blocks.7.attn1.to_x.weight").is_none());
    }

    fn save(path: &std::path::Path, tensors: &[(&str, &[usize], &[f32])]) {
        let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
        for (name, shape, values) in tensors {
            let start = data.len();
            data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            header.insert(name.to_string(), serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, data.len()] }));
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header);
        out.extend(data);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn adds_pairs_and_differences_and_tells_what_is_left() {
        let dir = std::env::temp_dir().join(format!("wan22_lora_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        save(&dir.join("base.safetensors"), &[("proj_out.weight", &[2, 2], &[1.0, 2.0, 3.0, 4.0]), ("proj_out.bias", &[2], &[1.0, 1.0]),
            ("scale_shift_table", &[1, 2, 1], &[5.0, 6.0])]);
        save(&dir.join("lora.safetensors"), &[("diffusion_model.head.head.lora_up.weight", &[2, 1], &[1.0, 2.0]),
            ("diffusion_model.head.head.lora_down.weight", &[1, 2], &[10.0, 20.0]), ("diffusion_model.head.head.diff", &[2, 2], &[0.5, 0.0, 0.0, 0.0]),
            ("diffusion_model.head.head.diff_b", &[2], &[0.0, 3.0]), ("diffusion_model.head.diff_m", &[1, 2, 1], &[1.0, 0.0]),
            ("diffusion_model.blocks.9.self_attn.k_img.diff_b", &[1], &[1.0]), ("diffusion_model.blocks.9.norm3.diff", &[1], &[1.0])]);
        let base = SafetensorReader::from_file(dir.join("base.safetensors")).unwrap();
        let lora = SafetensorReader::from_file(dir.join("lora.safetensors")).unwrap();
        assert_eq!(read(&base, &lora, "proj_out.weight").unwrap(), [11.5, 22.0, 23.0, 44.0]);
        assert_eq!(read(&base, &lora, "proj_out.bias").unwrap(), [1.0, 4.0]);
        assert_eq!(read(&base, &lora, "scale_shift_table").unwrap(), [6.0, 6.0]);
        let names = ["proj_out.weight", "proj_out.bias", "scale_shift_table"];
        assert_eq!(unused(&lora, &names, |_| false), ["diffusion_model.blocks.9.norm3.diff"]);
        assert!(unused(&lora, &names, |n| n.starts_with("blocks.9.")).is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
