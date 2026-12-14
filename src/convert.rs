//! Conversión directa de safetensors a HNFv10 para Gemma 4 MoE.
//!
//! El plan, los codificadores (HQ44, HQ8, HQ52), la importancia por experto, el HTF3 y la
//! configuración binaria son los del conversor v9.1, usado como biblioteca: cada formato sigue
//! teniendo una sola implementación. Aquí solo cambia el contenedor. Cada tensor va alineado a
//! 4 KiB dentro del componente de texto y su xxh3-128 se calcula mientras se escribe.
use crate::file::{reopen_verified, Builder};
use crate::format::xxh3_128;
use crate::metadata::{kind, Component, Metadata, Property, Step, Tensor, Value};
use crate::migrate::text_param;
use anyhow::{ensure, Context, Result};
use crate::moe_experimental::{emit_tensor_with_importance, make_plan_full, DenseFormat};
use crate::SafetensorReader;
use std::path::Path;

pub struct Options<'a> {
    pub model: &'a Path,
    pub out: &'a Path,
    pub dense: DenseFormat,
    pub importance: Option<&'a Path>,
    pub commit: &'a str,
    pub batch_rows: usize,
    /// Capas con el `down` de los expertos en HQ52.
    pub down_hq52: Vec<usize>,
}

fn layer_of(name: &str) -> i32 {
    name.strip_prefix("text.layer").and_then(|r| r.split('.').next()).and_then(|n| n.parse().ok()).unwrap_or(-1)
}

pub fn convert(o: &Options) -> Result<[u8; 16]> {
    ensure!(!o.out.exists(), "{} ya existe", o.out.display());
    let plan = make_plan_full(o.model, o.dense, &o.down_hq52)?;
    let tokenizer = crate::htf::build_htf(o.model)?;
    ensure!(tokenizer.len() > 64, "falta el tokenizer");
    let config = plan.binary_hints()?;
    // El binario tiene que decir lo mismo que la configuración del plan; lo que el binario no
    // trae va como propiedad tipada (hoy, final_logit_softcapping).
    let text_offset = u32::from_le_bytes(config[8..12].try_into().unwrap()) as usize;
    let expected = crate::hints::TextModelConfigBin::from_json(&plan.text).to_bytes();
    ensure!(config.get(text_offset..text_offset + 128) == Some(&expected[..]), "la configuración binaria no coincide con el plan");
    let softcap = plan.text["final_logit_softcapping"].as_f64().context("falta final_logit_softcapping en el plan")?;
    let template = std::fs::read(o.model.join("chat_template.jinja")).ok();
    let base_id = crate::base_id::compute(o.model)?;
    let reader = SafetensorReader::from_folder(o.model)?;

    // El texto: un tensor tras otro, cada uno alineado a 4 KiB.
    let mut importance_files = Vec::new();
    let mut builder = Builder::create(o.out)?;
    let (text_at, text_size, layout, hashes) = builder.tensors(&plan.tensors, |t| (t.canonical.as_str(), t.bytes), |i, t, hashing| {
        let raw = reader.read_raw(&t.source)?;
        let importance = match (o.importance, t.canonical.find(".moe.experts.")) {
            (Some(dir), Some(pos)) => {
                let layer = t.canonical.strip_prefix("text.").and_then(|n| n.split('.').next()).context("nombre de experto")?;
                let kind = t.canonical[pos + ".moe.experts.".len()..].trim_end_matches(".weight");
                let bytes = std::fs::read(dir.join(format!("{layer}.{kind}.f32"))).with_context(|| format!("importancia de {}", t.canonical))?;
                let values: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                ensure!(values.len() == t.physical_shape[0] * t.physical_shape[2], "{}: importancia de {} valores", t.canonical, values.len());
                ensure!(values.iter().all(|v| v.is_finite() && *v >= 0.0), "{}: importancia no válida", t.canonical);
                importance_files.push(xxhash_rust::xxh3::xxh3_64(&bytes));
                Some(values)
            }
            _ => None,
        };
        emit_tensor_with_importance(hashing, t, raw, o.batch_rows, importance.as_deref())?;
        eprintln!("{}/{} {}", i + 1, plan.tensors.len(), t.canonical);
        Ok(xxhash_rust::xxh3::xxh3_64(raw))
    })?;
    let (tok_at, tok_hash) = builder.resource(&tokenizer)?;
    let (cfg_at, cfg_hash) = builder.resource(&config)?;
    let tpl = match &template {
        Some(bytes) => Some(builder.resource(bytes)?),
        None => None,
    };

    let mut md = Metadata::default();
    let mut weight_bytes = 0;
    for (i, t) in plan.tensors.iter().enumerate() {
        let shape: Vec<u64> = t.physical_shape.iter().map(|&d| d as u64).collect();
        let experts = if t.canonical.contains(".moe.experts.") { u32::try_from(shape[0])? } else { 0 };
        md.tensors.push(Tensor {
            name: t.canonical.clone(), component: 1, layer: layer_of(&t.canonical), dtype: t.dtype.clone(),
            logical_last: *t.logical_shape.last().context("forma vacía")? as u64, shape,
            offset: text_at + layout[i], size: t.bytes, experts, hash: hashes[i].0,
            source: t.source.clone(), source_hash: hashes[i].1 });
        weight_bytes += t.bytes;
    }
    let n = md.tensors.len() as u32;
    md.components.push(Component::new(1, kind::TEXT, true, "texto", text_at, text_size, 0, n, weight_bytes, [0; 16]));
    md.components.push(Component::new(2, kind::TOKENIZER, true, "tokenizer HTF3", tok_at, tokenizer.len() as u64, n, 0, 0, tok_hash));
    md.components.push(Component::new(3, kind::CONFIG, true, "configuración TNIH", cfg_at, config.len() as u64, n, 0, 0, cfg_hash));
    if let (Some((at, hash)), Some(bytes)) = (tpl, &template) {
        md.components.push(Component::new(4, kind::TEMPLATE, false, "chat_template.jinja", at, bytes.len() as u64, n, 0, 0, hash));
    }
    md.properties.push((3, Property { key: "final_logit_softcapping".into(), value: Value::Real(softcap) }));
    // Las marcas del chat, con las de imagen y audio, comprobadas contra la plantilla.
    if let Some(bytes) = &template { crate::chat::push(&mut md, 3, crate::chat::gemma4_marks(bytes, &crate::chat::tokenizer_config(o.model)?)?); }
    for i in 0..md.components.len() { md.components[i].composite = md.composite(&md.components[i]); }

    let mut params = vec![
        Property { key: "dense".into(), value: Value::Str(format!("{:?}", o.dense)) },
        Property { key: "experts_down_hq52".into(), value: Value::Str(o.down_hq52.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(",")) },
        Property { key: "base_id".into(), value: Value::Str(base_id) },
        Property { key: "source_model".into(), value: Value::Str(o.model.display().to_string()) },
        Property { key: "calibration".into(), value: Value::Str(if o.importance.is_some() { "imatrix_expert_importance" } else { "none_unit_importance" }.into()) },
    ];
    if let Some(dir) = o.importance {
        params.push(Property { key: "importance_dir".into(), value: Value::Str(dir.display().to_string()) });
        let all: Vec<u8> = importance_files.iter().flat_map(|h| h.to_le_bytes()).collect();
        params.push(Property { key: "importance_files_xxh3_128".into(), value: Value::Bytes(xxh3_128(&all).to_vec()) });
    }
    if let Some(p) = text_param("experimental", &serde_json::json!(true)) { params.push(p); }
    let identity = md.identity();
    md.provenance.push(Step::convert(o.commit, identity, params));
    builder.finish(md)?;

    reopen_verified(o.out, identity)?;
    Ok(identity)
}
