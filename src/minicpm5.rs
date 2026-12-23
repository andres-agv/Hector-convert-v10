//! Conversión de MiniCPM5 MoE (`openbmb/MiniCPM5-15B-A2.5B`, `model_type: minicpm5_moe`) a HNFv10.
//!
//! Es un transformer de los de siempre con tres piezas que el motor ya conoce de otros modelos:
//! la atención con puerta de salida de Qwen3.5 (q_proj saca, por cabeza, la consulta y la puerta;
//! aquí sin normas de q ni k), el MoE con experto compartido de Qwen y el enrutador de Inkling 2
//! (sigmoide más un sesgo para elegir, pesos normalizados y multiplicados por `routed_scaling_factor`).
//! Las primeras `first_k_dense_replace` capas llevan una MLP densa en vez del MoE. La referencia es
//! `models/minicpm5_moe` de transformers; su `conversion_mapping.py` solo renombra `q_proj` a
//! `q_gate_proj` y junta los expertos, como en qwen2_moe.
//!
//! Nombres canónicos (todo bajo `text.`):
//!
//! | checkpoint (`model.`) | canónico | |
//! |---|---|---|
//! | `embed_tokens.weight`, `lm_head.weight`, `norm.weight` | `token_embedding.weight`, `lm_head.weight`, `final_norm.weight` | |
//! | `layers.N.input_layernorm`, `post_attention_layernorm` | `layerN.ln_attn_in`, `ln_attn_out` | RMSNorm con el peso tal cual |
//! | `self_attn.q_proj` `[2·H·D, hidden]` | `attn.q_proj` | por cabeza, D de consulta y D de puerta |
//! | `self_attn.k_proj`, `v_proj`, `o_proj` | `attn.k_proj`, `v_proj`, `o_proj` | |
//! | `mlp.gate_proj`, `up_proj`, `down_proj` (capas densas) | `mlp.gate`, `mlp.up`, `mlp.down` | |
//! | `mlp.shared_experts.*_proj` | `mlp.gate`, `mlp.up`, `mlp.down` | el experto compartido, sin puerta |
//! | `mlp.gate.weight`, `mlp.gate.e_score_correction_bias` | `moe.router.weight`, `moe.router.bias` (FP32) | |
//! | `mlp.experts.E.gate_proj`, `up_proj` | `moe.experts.gate_up.weight` `[E, 2I, hidden]` | por experto, sus gate y luego sus up |
//! | `mlp.experts.E.down_proj` | `moe.experts.down.weight` `[E, hidden, I]` | |
//!
//! También se aceptan los nombres de transformers (`q_gate_proj`, `experts.gate_up_proj` y
//! `experts.down_proj` ya juntos), que es como guarda el sintético.
//!
//! Los escalones van por grupos, como en Qwen3.5 (`emb`, `head`, `attn`, `mlp`, `mlp_down`,
//! `experts`); `mlp` es la MLP densa y el experto compartido. Con importancia, la de los expertos va
//! por experto en `<dir>/model.layers.N.mlp.experts.gate_up_proj.f32` y `…down_proj.f32` (los
//! nombres de transformers), `[E, columnas]`.
use crate::file::{open, verify_tensors, Builder};
use crate::format::align_up;
use crate::hints::binary::build_execution_hints_binary;
use crate::metadata::{kind, step, Component, Metadata, Property, Step, Tensor, Value};
use crate::qwen35::{emit, stored_bytes, Change, Hashing, Levels, Planned, TENSOR_ALIGN};
use crate::SafetensorReader;
use anyhow::{ensure, Context, Result};
use serde_json::json;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

pub struct Options<'a> {
    pub model: &'a Path,
    pub out: &'a Path,
    pub commit: &'a str,
    pub levels: Levels,
    /// Importancia por columna para lo que vaya en HQ44, HQ52 o hq31_g16 (como en Qwen3.5).
    pub importance: Option<&'a Path>,
    /// Capas con el `down` de los expertos en HQ52 en vez de HQ44 (pide `experts=hq44`).
    pub experts_down_hq52: &'a [usize],
}

/// ¿Es un checkpoint de MiniCPM5 MoE?
pub fn is_minicpm5(model: &Path) -> bool {
    std::fs::read(model.join("config.json")).ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .map_or(false, |c| c["model_type"] == "minicpm5_moe")
}

/// De dónde sale un tensor: uno del checkpoint, o los de cada experto juntados por filas.
#[derive(Debug, PartialEq)]
pub enum Mapped {
    One { canonical: String, layer: i32 },
    /// Un trozo de un tensor de expertos: `gate_up` lleva, por experto, gate (parte 0) y up (1).
    Expert { layer: i32, expert: usize, gate_up: bool, part: usize },
}

/// Nombre canónico de un tensor del checkpoint, o `None` si no es del modelo.
pub fn map_tensor(name: &str) -> Option<Mapped> {
    let one = |canonical: &str, layer: i32| Some(Mapped::One { canonical: canonical.into(), layer });
    match name {
        "lm_head.weight" => return one("lm_head.weight", -1),
        "model.embed_tokens.weight" => return one("token_embedding.weight", -1),
        "model.norm.weight" => return one("final_norm.weight", -1),
        _ => {}
    }
    let (index, part) = name.strip_prefix("model.layers.")?.split_once('.')?;
    let layer: i32 = index.parse().ok()?;
    if let Some(rest) = part.strip_prefix("mlp.experts.") {
        // Los de transformers, ya juntos: van como un solo tensor.
        match rest {
            "gate_up_proj" => return one(&format!("layer{layer}.moe.experts.gate_up.weight"), layer),
            "down_proj" => return one(&format!("layer{layer}.moe.experts.down.weight"), layer),
            _ => {}
        }
        let (expert, proj) = rest.split_once('.')?;
        let expert: usize = expert.parse().ok()?;
        let (gate_up, part) = match proj {
            "gate_proj.weight" => (true, 0), "up_proj.weight" => (true, 1), "down_proj.weight" => (false, 0),
            _ => return None,
        };
        return Some(Mapped::Expert { layer, expert, gate_up, part });
    }
    let canonical = match part {
        "input_layernorm.weight" => "ln_attn_in.weight",
        "post_attention_layernorm.weight" => "ln_attn_out.weight",
        "self_attn.q_proj.weight" | "self_attn.q_gate_proj.weight" => "attn.q_proj.weight",
        "self_attn.k_proj.weight" => "attn.k_proj.weight",
        "self_attn.v_proj.weight" => "attn.v_proj.weight",
        "self_attn.o_proj.weight" => "attn.o_proj.weight",
        "mlp.gate_proj.weight" | "mlp.shared_experts.gate_proj.weight" => "mlp.gate.weight",
        "mlp.up_proj.weight" | "mlp.shared_experts.up_proj.weight" => "mlp.up.weight",
        "mlp.down_proj.weight" | "mlp.shared_experts.down_proj.weight" => "mlp.down.weight",
        // Ojo: en el checkpoint `mlp.gate` es el enrutador, no la puerta de una MLP.
        "mlp.gate.weight" => "moe.router.weight",
        "mlp.gate.e_score_correction_bias" => "moe.router.bias",
        _ => return None,
    };
    one(&format!("layer{layer}.{canonical}"), layer)
}

/// Cuántos tensores tiene que haber: embedding, cabeza y norma final; por capa, dos normas y cuatro
/// de atención, más tres de la MLP densa o, con MoE, los tres del compartido, el enrutador con su
/// sesgo y los dos de expertos.
pub fn expected_tensors(layers: usize, dense: usize) -> usize {
    3 + dense * 9 + (layers - dense) * 13
}

/// La importancia de un tensor que va en HQ44, HQ52 o hq31_g16; vacía si no se calibra.
fn importance_for(dir: Option<&Path>, t: &Planned) -> Result<Vec<f32>> {
    let Some(dir) = dir else { return Ok(Vec::new()) };
    let calibrated = t.dtype == crate::hqs::v4::DTYPE || t.dtype == "hq52" || t.dtype == crate::hqs::g16::DTYPE;
    let experts = t.shape.len() == 3;
    if !calibrated || t.canonical.ends_with("token_embedding.weight") { return Ok(Vec::new()); }
    let cols = if experts { t.shape[0] * t.shape[2] } else { t.shape[1] };
    let path = dir.join(format!("{}.f32", t.source));
    let bytes = std::fs::read(&path).with_context(|| format!("falta la importancia {}", path.display()))?;
    ensure!(bytes.len() == cols * 4, "{}: la importancia trae {} bytes y se esperan {}", t.source, bytes.len(), cols * 4);
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// La configuración que entiende el motor: el camino general (`qwen2`) con todas las capas de
/// atención; lo demás va en propiedades.
fn hints(c: &serde_json::Value, vocab: usize) -> Result<serde_json::Value> {
    let field = |key: &str| c[key].as_u64().with_context(|| format!("falta {key}"));
    let head_dim = field("head_dim")?;
    Ok(json!({
        "arch": "qwen2", "dtype": "fp16",
        "num_hidden_layers": field("num_hidden_layers")?, "hidden_size": field("hidden_size")?,
        // La MLP más ancha es la densa; el experto compartido es más estrecho.
        "intermediate_size": field("intermediate_size")?,
        "vocab_size": vocab,
        "num_attention_heads": field("num_attention_heads")?, "num_key_value_heads": field("num_key_value_heads")?,
        "head_dim": head_dim, "attention_type": "gqa", "attention_bias": false,
        "qkv_layout": "separate", "use_qk_norm": false, "parallel_attention": false, "kv_layout": "BHSD",
        "mlp_type": "swiglu", "mlp_activation": "silu", "mlp_bias": false,
        "norm_type": "rmsnorm", "norm_bias": false, "rms_norm_eps": c["rms_norm_eps"].as_f64().context("falta rms_norm_eps")?,
        "pre_norm": true, "final_norm": true,
        "rope_type": "default", "rope_theta": c["rope_theta"].as_f64().context("falta rope_theta")?,
        "partial_rotary_factor": 1.0, "rope_dim": head_dim, "rope_partial": false, "rope_interleaved": false,
        "tie_word_embeddings": c["tie_word_embeddings"].as_bool().unwrap_or(false),
        "embedding_bias": false, "lm_head_bias": false,
        "max_position_embeddings": field("max_position_embeddings")?,
        "moe_enabled": false,
        "supports_flash_attention": false, "supports_paged_attention": false, "supports_sdpa": false
    }))
}

/// Lo que va en el escrito: un tensor del checkpoint, o los trozos de los expertos en orden.
struct Item { planned: Planned, parts: Vec<String> }

fn write_tensor(w: &mut dyn Write, reader: &SafetensorReader, item: &Item, imp: &[f32]) -> Result<(u64, u64)> {
    let t = &item.planned;
    if item.parts.is_empty() {
        let info = reader.tensor_info(&t.source).unwrap();
        let raw = reader.read_raw(&t.source)?;
        let hash = xxhash_rust::xxh3::xxh3_64(raw);
        if t.dtype == "fp32" {
            ensure!(info.dtype == "F32" || info.dtype == "BF16" || info.dtype == "F16", "{}: dtype {}", t.source, info.dtype);
            let n: usize = t.shape.iter().product();
            let bytes: Vec<u8> = (0..n).flat_map(|i| crate::qwen35::source_f32(raw, &info.dtype, i).to_le_bytes()).collect();
            w.write_all(&bytes)?;
            return Ok((0, hash));
        }
        return Ok((emit(w, t, raw, &info.dtype, imp)?, hash));
    }
    // Los trozos de un tensor de expertos: cada uno son filas enteras, así que cuantizarlos por
    // separado da lo mismo que el tensor entero. Con importancia, cada experto lleva la suya.
    let cols = *t.shape.last().unwrap();
    let per_expert = item.parts.len() / t.shape[0];
    let mut inexact = 0;
    let mut source = xxhash_rust::xxh3::Xxh3::new();
    for (i, name) in item.parts.iter().enumerate() {
        let info = reader.tensor_info(name).unwrap();
        ensure!(info.shape.len() == 2 && info.shape[1] == cols, "{name}: forma {:?}", info.shape);
        let raw = reader.read_raw(name)?;
        let part = Planned { canonical: t.canonical.clone(), source: name.clone(), layer: t.layer, shape: info.shape.clone(),
            change: Change::None, dtype: t.dtype, bytes: 0, parts: vec![] };
        let e = i / per_expert;
        let imp = if imp.is_empty() { imp } else { &imp[e * cols..(e + 1) * cols] };
        inexact += emit(w, &part, raw, &info.dtype, imp)?;
        source.update(raw);
    }
    Ok((inexact, source.digest()))
}

pub fn convert(o: &Options) -> Result<[u8; 16]> {
    ensure!(!o.out.exists(), "{} ya existe", o.out.display());
    let c: serde_json::Value = serde_json::from_slice(&std::fs::read(o.model.join("config.json"))?)?;
    ensure!(c["model_type"] == "minicpm5_moe", "requiere un checkpoint de MiniCPM5 MoE (model_type minicpm5_moe)");
    let layers = c["num_hidden_layers"].as_u64().context("falta num_hidden_layers")? as usize;
    let dense = c["first_k_dense_replace"].as_u64().unwrap_or(1) as usize;
    let experts = c["n_routed_experts"].as_u64().context("falta n_routed_experts")? as usize;
    ensure!(c["n_shared_experts"].as_u64().unwrap_or(1) == 1, "el motor lleva un solo experto compartido");
    ensure!(c["n_group"].as_u64().unwrap_or(1) == 1 && c["topk_group"].as_u64().unwrap_or(1) == 1,
        "enrutado por grupos (n_group > 1): el motor no lo hace");
    ensure!(c["norm_topk_prob"].as_bool().unwrap_or(true), "el enrutador del motor normaliza los pesos elegidos");
    ensure!(c["use_gated_attention"].as_bool().unwrap_or(true), "MiniCPM5 sin puerta en la atención: no se conoce");
    ensure!(c["rope_scaling"].is_null(), "rope_scaling: el motor no lo aplica a este modelo");
    ensure!(dense <= layers, "first_k_dense_replace mayor que las capas");
    ensure!(o.experts_down_hq52.iter().all(|&l| l >= dense && l < layers),
        "--experts-down-hq52 nombra una capa sin expertos o que el modelo no tiene");
    let reader = SafetensorReader::from_folder(o.model)?;

    // Los trozos de cada tensor de expertos: (capa, gate_up) → (experto, parte) → nombre.
    let mut pieces: BTreeMap<(i32, bool), BTreeMap<(usize, usize), String>> = BTreeMap::new();
    let mut items: Vec<Item> = Vec::new();
    let tied = c["tie_word_embeddings"].as_bool().unwrap_or(false);
    for (name, info) in reader.iter_tensors() {
        if tied && name == "lm_head.weight" { continue; }
        let mapped = map_tensor(name).with_context(|| format!("{name}: tensor que esta conversión no conoce"))?;
        ensure!(["BF16", "F16", "F32"].contains(&info.dtype.as_str()), "{name}: dtype {} no admitido", info.dtype);
        match mapped {
            Mapped::Expert { layer, expert, gate_up, part } => {
                ensure!(expert < experts, "{name}: experto fuera de n_routed_experts");
                pieces.entry((layer, gate_up)).or_default().insert((expert, part), name.to_string());
            }
            Mapped::One { canonical, layer } => {
                let shape = info.shape.clone();
                let elements: u64 = shape.iter().map(|&d| d as u64).product();
                // El sesgo del enrutador elige los expertos: se queda en FP32, como en el checkpoint.
                let dtype = if canonical.ends_with("moe.router.bias") { "fp32" } else { down_level(o, &canonical, layer, &shape)? };
                let bytes = if dtype == "fp32" { elements * 4 } else { stored_bytes(dtype, elements) };
                items.push(Item { planned: Planned { canonical: format!("text.{canonical}"), source: name.to_string(), layer, shape,
                    change: Change::None, dtype, bytes, parts: vec![] }, parts: vec![] });
            }
        }
    }
    for ((layer, gate_up), parts) in pieces {
        let per = if gate_up { 2 } else { 1 };
        ensure!(parts.len() == experts * per && parts.keys().enumerate().all(|(i, &(e, p))| (e, p) == (i / per, i % per)),
            "capa {layer}: faltan trozos de los expertos");
        let first = reader.tensor_info(parts.values().next().unwrap()).unwrap();
        let (rows, cols) = (first.shape[0], first.shape[1]);
        let what = if gate_up { "gate_up" } else { "down" };
        let canonical = format!("layer{layer}.moe.experts.{what}.weight");
        let shape = vec![experts, rows * per, cols];
        let dtype = down_level(o, &canonical, layer, &shape)?;
        let elements: u64 = shape.iter().map(|&d| d as u64).product();
        items.push(Item { planned: Planned { canonical: format!("text.{canonical}"),
            // El nombre del tensor juntado en transformers: el de su importancia.
            source: format!("model.layers.{layer}.mlp.experts.{what}_proj"), layer, shape, change: Change::None, dtype,
            bytes: stored_bytes(dtype, elements), parts: vec![] }, parts: parts.into_values().collect() });
    }
    items.sort_by(|a, b| (a.planned.layer, &a.planned.canonical).cmp(&(b.planned.layer, &b.planned.canonical)));
    ensure!(items.len() == expected_tensors(layers, dense), "{} tensores y se esperaban {}", items.len(), expected_tensors(layers, dense));
    for l in 0..layers {
        let has = |suffix: &str| items.iter().any(|t| t.planned.canonical == format!("text.layer{l}.{suffix}"));
        ensure!(has("attn.q_proj.weight") && has("mlp.down.weight"), "la capa {l} no trae atención y MLP");
        ensure!(has("moe.experts.gate_up.weight") == (l >= dense) && has("moe.router.bias") == (l >= dense),
            "la capa {l} no trae el MoE que dice first_k_dense_replace");
    }
    // q_proj con la puerta: el doble de filas que cabezas por dimensión.
    let q = items.iter().find(|t| t.planned.canonical == "text.layer0.attn.q_proj.weight").unwrap();
    let (heads, head_dim) = (c["num_attention_heads"].as_u64().unwrap_or(0) as usize, c["head_dim"].as_u64().unwrap_or(0) as usize);
    ensure!(q.planned.shape[0] == 2 * heads * head_dim, "q_proj sin la puerta: {:?}", q.planned.shape);

    let embedding = items.iter().find(|t| t.planned.canonical == "text.token_embedding.weight").context("falta el embedding")?;
    let config = build_execution_hints_binary(&hints(&c, embedding.planned.shape[0])?)?;
    let tokenizer = crate::htf::build_htf(o.model)?;
    ensure!(tokenizer.len() > 64, "falta el tokenizer");
    let template = std::fs::read(o.model.join("chat_template.jinja")).ok();
    let base_id = crate::base_id::compute(o.model)?;

    let mut layout = Vec::with_capacity(items.len());
    let mut end = 0u64;
    for t in &items { let at = align_up(end, TENSOR_ALIGN); layout.push(at); end = at + t.planned.bytes; }
    let text_size = end;
    let mut hashes = Vec::with_capacity(items.len());
    let mut inexact = 0u64;
    let mut builder = Builder::create(o.out)?;
    let (text_at, _) = builder.payload(text_size, 4096, |w| {
        let mut written = 0u64;
        for (item, &at) in items.iter().zip(&layout) {
            w.write_all(&vec![0u8; (at - written) as usize])?;
            let mut hashing = Hashing { inner: &mut *w, state: xxhash_rust::xxh3::Xxh3::new(), written: 0 };
            let (n, source_hash) = write_tensor(&mut hashing, &reader, item, &importance_for(o.importance, &item.planned)?)?;
            inexact += n;
            let t = &item.planned;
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

    let mut md = Metadata::default();
    let mut weight_bytes = 0;
    for (i, item) in items.iter().enumerate() {
        let t = &item.planned;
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
    let integer = |key: &str| -> Result<Value> { Ok(Value::Int(c[key].as_i64().with_context(|| format!("falta {key}"))?)) };
    let mut properties = vec![
        ("layer_types", Value::Str("a".repeat(layers))),
        ("attn_output_gate", Value::Bool(true)),
        ("moe_experts", integer("n_routed_experts")?),
        ("moe_top_k", integer("num_experts_per_tok")?),
        ("moe_intermediate", integer("moe_intermediate_size")?),
        // El enrutador de Inkling 2: σ + sesgo elige, las σ elegidas normalizadas y por la escala.
        ("moe_router", Value::Str("sigmoid".into())),
        ("moe_route_scale", Value::Real(c["routed_scaling_factor"].as_f64().context("falta routed_scaling_factor")?)),
    ];
    // ChatML con las marcas de Qwen3.5, y el `<s>` con que la plantilla empieza la conversación.
    for (key, value) in crate::qwen35::chat_marks(false, template.as_deref())? {
        properties.push((key, Value::Str(value.into())));
    }
    if let Some(t) = &template {
        ensure!(String::from_utf8_lossy(t).trim_start().starts_with("{{- bos_token }}"), "la plantilla no empieza con bos_token");
        properties.push(("chat_begin", Value::Str("<s>".into())));
    }
    for (key, value) in properties {
        md.properties.push((3, Property { key: key.into(), value }));
    }
    crate::sampling::push(&mut md, 3, o.model)?;
    for i in 0..md.components.len() { md.components[i].composite = md.composite(&md.components[i]); }

    let identity = md.identity();
    md.provenance.push(Step { kind: step::CONVERT, state: step::COMPLETE, tool: "hnf10 convert".into(),
        version: env!("CARGO_PKG_VERSION").into(), commit: o.commit.into(), input: [0; 16], output: identity,
        calibration: String::new(), touched: vec![], params: vec![
            Property { key: "family".into(), value: Value::Str("minicpm5_moe".into()) },
            Property { key: "profile".into(), value: Value::Str(o.levels.describe()) },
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

/// El escalón de un tensor, con el `down` de los expertos en HQ52 en las capas que se pidan.
fn down_level(o: &Options, canonical: &str, layer: i32, shape: &[usize]) -> Result<&'static str> {
    let level = o.levels.of(canonical, shape)?;
    if canonical.ends_with("moe.experts.down.weight") && o.experts_down_hq52.contains(&(layer as usize)) {
        ensure!(level == crate::hqs::v4::DTYPE, "--experts-down-hq52 pide los expertos en HQ44 (experts=hq44)");
        return Ok("hq52");
    }
    Ok(level)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_of_the_checkpoint_and_of_transformers() {
        let one = |name: &str| match map_tensor(name) { Some(Mapped::One { canonical, layer }) => (canonical, layer), other => panic!("{other:?}") };
        assert_eq!(one("model.layers.3.self_attn.q_proj.weight"), ("layer3.attn.q_proj.weight".into(), 3));
        assert_eq!(one("model.layers.3.self_attn.q_gate_proj.weight"), ("layer3.attn.q_proj.weight".into(), 3));
        assert_eq!(one("model.layers.0.mlp.down_proj.weight").0, "layer0.mlp.down.weight");
        assert_eq!(one("model.layers.5.mlp.shared_experts.up_proj.weight").0, "layer5.mlp.up.weight");
        // `mlp.gate` es el enrutador, no la puerta de una MLP.
        assert_eq!(one("model.layers.5.mlp.gate.weight").0, "layer5.moe.router.weight");
        assert_eq!(one("model.layers.5.mlp.gate.e_score_correction_bias").0, "layer5.moe.router.bias");
        assert_eq!(one("model.layers.5.mlp.experts.gate_up_proj").0, "layer5.moe.experts.gate_up.weight");
        assert_eq!(one("model.norm.weight"), ("final_norm.weight".into(), -1));
        assert_eq!(map_tensor("model.layers.5.mlp.experts.17.up_proj.weight"),
            Some(Mapped::Expert { layer: 5, expert: 17, gate_up: true, part: 1 }));
        assert_eq!(map_tensor("model.layers.5.mlp.experts.17.down_proj.weight"),
            Some(Mapped::Expert { layer: 5, expert: 17, gate_up: false, part: 0 }));
        assert_eq!(map_tensor("model.layers.5.mlp.otra_cosa.weight"), None);
        assert_eq!(map_tensor("mtp.layers.0.weight"), None);
    }

    #[test]
    fn tensor_count() {
        assert_eq!(expected_tensors(28, 1), 3 + 9 + 27 * 13);
    }
}
