//! LoRA de la cabeza guardada en un HNF ya convertido (docs/HNFV10.md §28).
//!
//! Va como recurso opcional, sin tensores en el índice: un motor que no la conoce abre el fichero y
//! la pasa por alto. El payload es un safetensors con dos matrices FP16, `lm_head.lora_down`
//! [rango, ancho] y `lm_head.lora_up` [vocabulario, rango], esta ya multiplicada por la escala:
//! logits += lora_up · (lora_down · x). Los pesos del modelo no se tocan.
use crate::file::Session;
use crate::format::{align_up, xxh3_128, State, ALIGN};
use crate::metadata::{kind, step, Component, Metadata, Property, Step, Value};
use crate::pio::FileExt;
use crate::safetensor::SafetensorReader;
use anyhow::{bail, ensure, Context, Result};
use half::f16;
use std::path::Path;

const HEAD: &str = "text.lm_head.weight";

/// Una LoRA de la cabeza, lista para guardar.
pub struct HeadLora { pub rank: usize, pub width: usize, pub vocab: usize, pub scale: f64, down: Vec<f32>, up: Vec<f32> }

/// Lee la carpeta de un adaptador PEFT: `adapter_config.json` y `adapter_model.safetensors`. Se niega si
/// trae algo más que la cabeza o algo que cambiaría el resultado y aquí no se aplica.
pub fn read_peft(dir: &Path) -> Result<HeadLora> {
    let config = dir.join("adapter_config.json");
    let c: serde_json::Value = serde_json::from_slice(&std::fs::read(&config).with_context(|| format!("no leo {}", config.display()))?)
        .with_context(|| config.display().to_string())?;
    let set = |key: &str| !matches!(&c[key], serde_json::Value::Null | serde_json::Value::Bool(false))
        && c[key].as_array().map_or(true, |a| !a.is_empty()) && c[key].as_object().map_or(true, |o| !o.is_empty());
    for key in ["use_dora", "modules_to_save", "rank_pattern", "alpha_pattern", "lora_bias", "trainable_token_indices"] {
        ensure!(!set(key), "{}: usa {key}, que no se sabe aplicar", config.display());
    }
    ensure!(c["bias"].is_null() || c["bias"] == "none", "{}: trae sesgos, que no se saben aplicar", config.display());

    let reader = SafetensorReader::from_file(dir.join("adapter_model.safetensors"))?;
    let (mut down, mut up, mut others) = (None, None, Vec::new());
    for (name, _) in reader.iter_tensors() {
        match name.strip_prefix("base_model.model.").unwrap_or(name) {
            "lm_head.lora_A.weight" => down = Some(name.to_string()),
            "lm_head.lora_B.weight" => up = Some(name.to_string()),
            _ => others.push(name.to_string()),
        }
    }
    others.sort();
    ensure!(others.is_empty(), "solo se admiten LoRA de la cabeza (lm_head); esta toca también {} matrices, como {}", others.len(), others[0]);
    let (down, up) = (down.context("falta lm_head.lora_A")?, up.context("falta lm_head.lora_B")?);
    let shape = |name: &str| -> Result<[usize; 2]> { reader.shape(name).unwrap_or(&[]).try_into().with_context(|| format!("{name}: no es una matriz")) };
    let ([rank, width], [vocab, up_rank]) = (shape(&down)?, shape(&up)?);
    ensure!(rank > 0 && rank == up_rank, "las dos matrices no tienen el mismo rango ({rank} y {up_rank})");
    ensure!(c["r"].as_u64() == Some(rank as u64), "la configuración dice rango {} y las matrices, {rank}", c["r"]);
    let alpha = c["lora_alpha"].as_f64().context("falta lora_alpha")?;
    let scale = if c["use_rslora"] == true { alpha / (rank as f64).sqrt() } else { alpha / rank as f64 };
    Ok(HeadLora { rank, width, vocab, scale, down: reader.read(&down)?, up: reader.read(&up)? })
}

fn fp16(values: &[f32], factor: f64, out: &mut Vec<u8>) -> Result<()> {
    for &v in values {
        let x = f16::from_f64(f64::from(v) * factor);
        ensure!(x.is_finite(), "un valor de la LoRA no cabe en FP16: {v}");
        out.extend_from_slice(&x.to_le_bytes());
    }
    Ok(())
}

/// El safetensors que va dentro del HNF.
fn payload(l: &HeadLora) -> Result<Vec<u8>> {
    let first = 2 * l.rank * l.width;
    let mut header = serde_json::json!({
        "lm_head.lora_down": {"dtype": "F16", "shape": [l.rank, l.width], "data_offsets": [0, first]},
        "lm_head.lora_up": {"dtype": "F16", "shape": [l.vocab, l.rank], "data_offsets": [first, first + 2 * l.vocab * l.rank]},
    }).to_string();
    while header.len() % 8 != 0 { header.push(' '); }
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    fp16(&l.down, 1.0, &mut out)?;
    fp16(&l.up, l.scale, &mut out)?;
    Ok(out)
}

fn commit(session: &mut Session, mut md: Metadata, action: &str, commit: &str, params: Vec<Property>) -> Result<()> {
    let input = session.current().header.identity;
    let output = md.identity();
    let mut all = vec![Property { key: "action".into(), value: Value::Str(action.into()) }];
    all.extend(params);
    md.provenance.push(Step { kind: step::LORA, state: step::COMPLETE, tool: "hnf10 lora".into(), version: env!("CARGO_PKG_VERSION").into(),
        commit: commit.into(), input, output, calibration: String::new(), touched: vec![], params: all });
    session.commit(md, State::Complete)?;
    Ok(())
}

/// Guarda la LoRA en el propio fichero, detrás de lo que hay; si ya llevaba una, la sustituye (los bytes
/// de la anterior se quedan sin usar). Primero el payload y después los metadatos y la cabecera (§2): si
/// se corta, sigue mandando lo de antes. `source` dice de dónde sale y con qué licencia.
pub fn add(path: &Path, lora: &HeadLora, name: &str, source: &str, version: &str) -> Result<()> {
    ensure!(!name.trim().is_empty(), "la LoRA necesita un nombre");
    let mut session = Session::begin(path)?;
    let mut md = session.current().metadata.clone();
    let head = md.tensors.iter().find(|t| t.name == HEAD).with_context(|| format!("{} no trae {HEAD}", path.display()))?;
    ensure!(head.shape == [lora.vocab as u64, lora.width as u64], "la LoRA es para una cabeza de {}x{} y la del modelo es de {:?}",
        lora.vocab, lora.width, head.shape);
    let text = head.component;
    md.components.retain(|c| c.kind != kind::LORA);

    let bytes = payload(lora)?;
    let length = session.file().metadata()?.len();
    let offset = align_up(length.max(session.current().header.file_size), ALIGN);
    let mut padded = vec![0u8; (offset - length) as usize];
    padded.extend_from_slice(&bytes);
    session.file().write_all_at(&padded, length)?;
    session.file().sync_all()?;

    let id = md.components.iter().map(|c| c.id).max().unwrap_or(0) + 1;
    md.components.push(Component { id, kind: kind::LORA, required: false, name: name.into(), payload_offset: offset,
        payload_size: bytes.len() as u64, alignment: ALIGN as u32, weight_bytes: (2 * lora.rank * (lora.width + lora.vocab)) as u64,
        memory: None, first_tensor: md.tensors.len() as u32, tensor_count: 0, depends_on: Some(text),
        composite: [0; 16], bytes_hash: xxh3_128(&bytes) });
    commit(&mut session, md, "add", version, vec![
        Property { key: "name".into(), value: Value::Str(name.into()) },
        Property { key: "source".into(), value: Value::Str(source.into()) },
        Property { key: "rank".into(), value: Value::Int(lora.rank as i64) },
        Property { key: "scale".into(), value: Value::Real(lora.scale) }])
}

/// Deja el modelo sin LoRA. Si era lo último que se le hizo, sus tensores y su identidad vuelven a ser los de antes.
pub fn remove(path: &Path, version: &str) -> Result<()> {
    let mut session = Session::begin(path)?;
    let mut md = session.current().metadata.clone();
    let before = md.components.len();
    md.components.retain(|c| c.kind != kind::LORA);
    if md.components.len() == before { bail!("{} no lleva ninguna LoRA", path.display()); }
    commit(&mut session, md, "remove", version, vec![])
}
