//! Conversión de Muse Glimmer 1.5 30B INT4 (`meta-models/Muse-Glimmer-1.5-30B-INT4`, `model_type:
//! muse_glimmer`) a HNFv10, con su torre de visión y su borrador DFlash-2.
//!
//! No se recuantiza nada: Meta entrenó el modelo para su rejilla de 4 bits (una escala y un
//! desplazamiento FP16 por 256 pesos) y aquí se copian los mismos códigos, escalas y desplazamientos;
//! solo cambia cómo van colocados. Lo que viene en BF16 (normas, sesgos, proyectores, selector) pasa a FP16.
//!
//! | checkpoint | canónico |
//! |---|---|
//! | `model.language_model.embed_tokens`, `lm_head` | `text.token_embedding.weight`, `text.lm_head.weight` |
//! | `…layers.N.self_attn.{q,k,v,o}_proj`, `gate_proj` | `text.layerN.attn.{q,k,v,o}_proj.weight`, `attn.gate.weight` |
//! | `…layers.N.mlp.{gate,up,down}_proj` | `text.layerN.mlp.{gate,up,down}.weight` |
//! | `input_layernorm`, `post_attention_layernorm`, `pre_`/`post_feedforward_layernorm` | `ln_attn_in`, `ln_attn_post`, `ln_mlp_in`, `ln_mlp_post` |
//! | `model.vision_tower.*`, `vision_adapter`, `vision_projection` | `vision.*` (`glimmer_parts.rs`) |
//! | el repositorio `-assistant` | `draft.*` (`glimmer_parts.rs`) |
//!
//! Las filas de q y k van en el orden `rotate_half` de Hugging Face, como en el checkpoint.
use crate::file::{open, verify_tensors, Builder};
use crate::format::align_up;
use crate::glimmer_parts::{self as parts, Item, Packing};
use crate::hints::binary::build_execution_hints_binary;
use crate::metadata::{kind, step, Component, Metadata, Property, Step, Tensor, Value};
use crate::qwen35::{Hashing, TENSOR_ALIGN};
use crate::SafetensorReader;
use anyhow::{ensure, Context, Result};
use serde_json::json;
use std::path::Path;

pub struct Options<'a> {
    pub model: &'a Path,
    pub out: &'a Path,
    pub commit: &'a str,
    /// La carpeta del repositorio `-assistant`; sin ella, el HNF va sin acelerador.
    pub draft: Option<&'a Path>,
}

pub fn is_glimmer(model: &Path) -> bool {
    std::fs::read(model.join("config.json")).ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .map_or(false, |c| c["model_type"] == "muse_glimmer")
}

/// Nombre canónico de un módulo del texto (sin `.weight…`), con su capa.
fn map_text(module: &str) -> Option<(String, i32)> {
    match module {
        "lm_head" => return Some(("text.lm_head.weight".into(), -1)),
        "model.language_model.embed_tokens" => return Some(("text.token_embedding.weight".into(), -1)),
        "model.language_model.norm" => return Some(("text.final_norm.weight".into(), -1)),
        _ => {}
    }
    let (layer, part) = module.strip_prefix("model.language_model.layers.")?.split_once('.')?;
    let layer: i32 = layer.parse().ok()?;
    let canonical = match part {
        "self_attn.q_proj" => "attn.q_proj", "self_attn.k_proj" => "attn.k_proj", "self_attn.v_proj" => "attn.v_proj",
        "self_attn.o_proj" => "attn.o_proj", "self_attn.gate_proj" => "attn.gate",
        "mlp.gate_proj" => "mlp.gate", "mlp.up_proj" => "mlp.up", "mlp.down_proj" => "mlp.down",
        "input_layernorm" => "ln_attn_in", "post_attention_layernorm" => "ln_attn_post",
        "pre_feedforward_layernorm" => "ln_mlp_in", "post_feedforward_layernorm" => "ln_mlp_post",
        _ => return None,
    };
    Some((format!("text.layer{layer}.{canonical}.weight"), layer))
}

/// Una letra por capa: la primera de `names` o la segunda, según su tipo.
fn letters(types: &serde_json::Value, count: usize, names: [(&str, char); 2]) -> Result<String> {
    let list = types.as_array().context("falta layer_types")?;
    ensure!(list.len() == count, "layer_types nombra {} capas y hay {count}", list.len());
    list.iter().map(|t| names.iter().find(|n| t == n.0).map(|n| n.1).with_context(|| format!("tipo de capa desconocido: {t}"))).collect()
}

/// Lo que da forma al texto, comprobado: si el modelo trae algo que aquí no se describe, mejor parar.
fn check_text(text: &serde_json::Value) -> Result<String> {
    let int = |key: &str| text[key].as_u64().map(|v| v as usize).with_context(|| format!("falta text_config.{key}"));
    let layers = int("num_hidden_layers")?;
    let types = letters(&text["layer_types"], layers, [("sliding_attention", 's'), ("full_attention", 'g')])?;
    ensure!(text["attention_bias"] == false && text["tie_word_embeddings"] == false && text["hidden_activation"] == "silu",
        "sesgos, cabeza atada o activación que esta conversión no conoce");
    let theta = text["rope_parameters"]["rope_theta"].as_f64().context("falta rope_parameters.rope_theta")?;
    let per_layer = text["layer_rope_theta"].as_array().context("falta layer_rope_theta")?;
    ensure!(per_layer.len() == layers && types.chars().zip(per_layer).all(|(c, t)| t.as_f64() == Some(if c == 's' { theta } else { 0.0 })),
        "se esperaba RoPE en las capas con ventana y ninguno en las completas");
    ensure!(text["rope_parameters"]["rope_type"] == "default", "tipo de RoPE desconocido");
    Ok(types)
}

fn text_hints(text: &serde_json::Value) -> Result<serde_json::Value> {
    let field = |key: &str| text[key].as_u64().with_context(|| format!("falta text_config.{key}"));
    Ok(json!({
        "arch": "muse_glimmer", "dtype": "fp16",
        "num_hidden_layers": field("num_hidden_layers")?, "hidden_size": field("hidden_size")?,
        "intermediate_size": field("intermediate_size")?, "vocab_size": field("vocab_size")?,
        "num_attention_heads": field("num_attention_heads")?, "num_key_value_heads": field("num_key_value_heads")?,
        "head_dim": field("head_dim")?, "attention_type": "gqa", "attention_bias": false,
        "qkv_layout": "separate", "use_qk_norm": false, "parallel_attention": false, "kv_layout": "BHSD",
        "mlp_type": "swiglu", "mlp_activation": "silu", "mlp_bias": false,
        "norm_type": "rmsnorm", "norm_bias": false, "rms_norm_eps": text["rms_norm_eps"].as_f64().context("falta rms_norm_eps")?,
        "pre_norm": true, "final_norm": true, "rope_type": "default",
        "rope_theta": text["rope_parameters"]["rope_theta"].as_f64().context("falta rope_theta")?, "partial_rotary_factor": 1.0,
        "rope_dim": field("head_dim")?, "rope_partial": false, "rope_interleaved": false, "tie_word_embeddings": false,
        "embedding_bias": false, "lm_head_bias": false,
        "max_position_embeddings": field("max_position_embeddings")?,
        "moe_enabled": false, "supports_flash_attention": false, "supports_paged_attention": false, "supports_sdpa": false
    }))
}

fn text_plan(reader: &SafetensorReader, text: &serde_json::Value) -> Result<Vec<Item>> {
    let int = |key: &str| text[key].as_u64().map(|v| v as usize).with_context(|| format!("falta text_config.{key}"));
    let (h, inter, vocab) = (int("hidden_size")?, int("intermediate_size")?, int("vocab_size")?);
    let (q, kv) = (int("num_attention_heads")? * int("head_dim")?, int("num_key_value_heads")? * int("head_dim")?);
    let mut items = parts::collect(reader, |name| {
        if name.starts_with("model.vision_") { return Ok(None); }
        map_text(parts::module_of(name)).map(Some).with_context(|| format!("{name}: tensor que esta conversión no conoce"))
    })?;
    for t in &items {
        let part = t.canonical.trim_end_matches(".weight").rsplit_once("layer").map_or(t.canonical.as_str(), |(_, p)| p);
        let part = part.split_once('.').map_or(part, |(_, p)| p);
        let shape = match part {
            "token_embedding.weight" | "lm_head.weight" => vec![vocab, h],
            "attn.q_proj" | "attn.gate" => vec![q, h], "attn.k_proj" | "attn.v_proj" => vec![kv, h], "attn.o_proj" => vec![h, q],
            "mlp.gate" | "mlp.up" => vec![inter, h], "mlp.down" => vec![h, inter],
            _ => vec![h],
        };
        ensure!(t.shape == shape, "{}: forma {:?}, se esperaba {shape:?}", t.canonical, t.shape);
        ensure!((t.packing == Packing::Fq4) == (shape.len() == 2), "{}: no viene en el formato que dice packed_quant_config", t.canonical);
    }
    let expected = 3 + 12 * int("num_hidden_layers")?;
    ensure!(items.len() == expected, "{} tensores de texto y se esperaban {expected}", items.len());
    parts::sort(&mut items);
    Ok(items)
}

/// El turno de Muse: `<|start|>rol[ to=destinatario]<|message|>…` cerrado con `<|eom|>` (sigue) o `<|eot|>`
/// (acaba). No cabe en las `chat_*` de ChatML. Cada marca se comprueba contra la plantilla.
fn channel_marks(template: &str, special: &dyn Fn(&str) -> Result<i64>) -> Result<Vec<(&'static str, Value)>> {
    let mut out = Vec::new();
    for (key, mark, written) in [
        ("channel_start", "<|start|>", "'<|start|>assistant'"), ("channel_message", "<|message|>", "<|message|>"),
        ("channel_end", "<|eom|>", "'<|eom|>'"), ("channel_turn_end", "<|eot|>", "'<|eot|>'")] {
        ensure!(template.contains(written), "la plantilla no escribe {mark} ({key})");
        special(mark)?;
        out.push((key, Value::Str(mark.into())));
    }
    for (key, recipient) in [("channel_reasoning", "self"), ("channel_commentary", "commentary"), ("channel_answer", "user")] {
        ensure!(template.contains(&format!("\"{recipient}\"")), "la plantilla no nombra al destinatario {recipient}");
        out.push((key, Value::Str(recipient.into())));
    }
    Ok(out)
}

/// Cómo quiere el fabricante que se use como agente: los niveles de esfuerzo, el de los agentes y cómo
/// llama a las herramientas. El muestreo (`sampling_*`) es el mismo para todo y sale de
/// `generation_config.json`. La ficha recomienda `high` o `xhigh` para agentes; se guarda `high`.
fn agent_properties(template: &str) -> Result<Vec<(&'static str, Value)>> {
    let levels = template.split_once("reasoning_effort_map = {").and_then(|(_, r)| r.split_once('}'))
        .context("la plantilla no trae reasoning_effort_map")?.0;
    let levels: Vec<(String, u32)> = levels.split(',').map(|p| {
        let (name, value) = p.split_once(':').context("reasoning_effort_map que no se entiende")?;
        Ok((name.trim().trim_matches('\'').to_string(), value.trim().parse()?))
    }).collect::<Result<_>>()?;
    let default = template.split_once("reasoning_effort | default('").and_then(|(_, r)| r.split_once('\''))
        .context("la plantilla no dice el esfuerzo por defecto")?.0;
    for level in [default, AGENT_EFFORT] { ensure!(levels.iter().any(|l| l.0 == level), "la plantilla no conoce el esfuerzo {level}"); }
    for mark in ["<atem:function_calls>", "<atem:invoke name=\"", "<atem:parameter name=\"", "one tool call per message", "<tool_output name=\""] {
        ensure!(template.contains(mark), "la plantilla no escribe {mark}: las herramientas no van como se esperaba");
    }
    Ok(vec![
        ("reasoning_efforts", Value::Str(levels.iter().map(|(n, v)| format!("{n}={v}")).collect::<Vec<_>>().join(","))),
        ("reasoning_effort_default", Value::Str(default.into())),
        ("agent_reasoning_effort", Value::Str(AGENT_EFFORT.into())),
        ("tool_syntax", Value::Str("atem_xml".into())),
        ("tool_calls_open", Value::Str("<atem:function_calls>".into())),
        ("tool_calls_close", Value::Str("</atem:function_calls>".into())),
        ("tool_calls_per_message", Value::Int(1)),
    ])
}
const AGENT_EFFORT: &str = "high";

/// Lo que el motor necesita saber del texto y no cabe en la configuración binaria.
fn text_properties(text: &serde_json::Value, types: &str) -> Result<Vec<(&'static str, Value)>> {
    let real = |key: &str| -> Result<Value> { Ok(Value::Real(text[key].as_f64().with_context(|| format!("falta text_config.{key}"))?)) };
    Ok(vec![
        ("text_family", Value::Str("muse_glimmer".into())),
        ("layer_types", Value::Str(types.into())),
        ("sliding_window", Value::Int(text["sliding_window"].as_i64().context("falta sliding_window")?)),
        // Las capas completas (`g`) no llevan posición.
        ("rope_global_layers", Value::Bool(false)),
        ("rope_layout", Value::Str("rotate_half".into())),
        // σ(gate · x) multiplica la salida de la atención antes de `o_proj`.
        ("attn_gate", Value::Str("output_sigmoid".into())),
        // q y k con RMSNorm por cabeza sin pesos; q, además, por esta escala.
        ("qk_norm", Value::Str("rms_unscaled".into())), ("q_scale", real("qk_scale_factor")?),
        // Las cuatro normas de cada capa multiplican por 1 + peso; la final, por el peso.
        ("layer_norm_weight_offset", Value::Real(1.0)), ("final_norm_weight_offset", Value::Real(0.0)),
        ("post_norm_eps", real("post_norm_eps")?),
        // El embebido pasa por una RMSNorm sin pesos; el borrador lo usa sin ella.
        ("embed_norm", Value::Str("rms_unscaled".into())),
        ("output_multiplier", real("output_multiplier")?), ("final_logit_softcapping", real("final_logit_softcapping")?),
    ])
}

/// Con qué se entrenó además de los pesos (`qat_quantization_spec.json`): las entradas de las matrices en
/// INT8 por token y la K/V de las capas completas en 4 bits. El motor puede no aplicarlo (el fabricante lo
/// admite para las entradas), pero es lo que el modelo espera.
fn trained_quantization(spec: &serde_json::Value, types: &str) -> Result<Vec<(&'static str, Value)>> {
    const FORMULA: &str = "span = where(high - low > 0, high - low, abs(high)); scale = fp16(max(span / 15.0, 2^-24)); \
        offset = fp16(low / scale); q = rtne(x / scale - offset).clamp(0, 15); dequant = (q + offset) * scale";
    let (kv, act) = (&spec["kv_cache"], &spec["activations"]);
    ensure!(kv["format"] == "fractional_q4" && kv["formula"] == FORMULA, "caché K/V cuantizada de otra forma que la conocida");
    ensure!(act["format"] == "int8" && act["granularity"] == "dynamic_per_token" && act["symmetry"] == "symmetric",
        "activaciones cuantizadas de otra forma que la conocida");
    let layers: Vec<u64> = kv["layer_indices"].as_array().context("falta kv_cache.layer_indices")?.iter().filter_map(|v| v.as_u64()).collect();
    ensure!(layers.iter().copied().eq(types.chars().enumerate().filter(|c| c.1 == 'g').map(|c| c.0 as u64)),
        "la caché K/V cuantizada no es la de las capas completas");
    Ok(vec![
        ("kv_quant", Value::Str("fq4".into())),
        ("kv_quant_group", Value::Int(kv["group_size"].as_i64().context("falta kv_cache.group_size")?)),
        ("kv_quant_layers", Value::Str("g".into())),
        ("activation_quant", Value::Str("int8_symmetric_per_token".into())),
    ])
}

pub fn convert(o: &Options) -> Result<[u8; 16]> {
    ensure!(!o.out.exists(), "{} ya existe", o.out.display());
    let read_json = |path: &Path| -> Result<serde_json::Value> {
        serde_json::from_slice(&std::fs::read(path).with_context(|| format!("falta {}", path.display()))?).with_context(|| path.display().to_string())
    };
    let root = read_json(&o.model.join("config.json"))?;
    ensure!(root["model_type"] == "muse_glimmer", "requiere un checkpoint de Muse Glimmer");
    ensure!(root["quantization_config"]["quant_method"] == "fractional_q4" && root["quantization_config"]["group_size"] == 256,
        "requiere el repositorio INT4 oficial (fractional_q4, grupos de 256): recuantizar el BF16 pierde calidad");
    let text = &root["text_config"];
    let types = check_text(text)?;
    let reader = SafetensorReader::from_folder(o.model)?;
    let texts = text_plan(&reader, text)?;
    let vision = parts::vision_plan(&reader, &root)?;
    let draft_config = o.draft.map(|d| read_json(&d.join("config.json"))).transpose()?;
    let draft_reader = o.draft.map(SafetensorReader::from_folder).transpose()?;
    let draft = match (&draft_reader, &draft_config) { (Some(r), Some(c)) => parts::draft_plan(r, c, text)?, _ => vec![] };

    let template_bytes = std::fs::read(o.model.join("chat_template.jinja")).context("falta chat_template.jinja")?;
    let template = std::str::from_utf8(&template_bytes)?;
    let tokenizer_json = read_json(&o.model.join("tokenizer.json"))?;
    let special = |content: &str| -> Result<i64> {
        tokenizer_json["added_tokens"].as_array().context("tokenizer.json sin added_tokens")?.iter()
            .find(|t| t["content"] == content).and_then(|t| t["id"].as_i64()).with_context(|| format!("el tokenizer no trae {content}"))
    };
    let generation = read_json(&o.model.join("generation_config.json"))?;
    let stops = generation["eos_token_id"].as_array().context("generation_config sin la lista eos_token_id")?.iter()
        .map(|v| v.as_i64().map(|v| v.to_string()).context("eos_token_id")).collect::<Result<Vec<_>>>()?.join(",");
    let processor = read_json(&o.model.join("processor_config.json"))?;
    let mut properties = text_properties(text, &types)?;
    properties.extend(trained_quantization(&read_json(&o.model.join("qat_quantization_spec.json"))?, &types)?);
    properties.push(("stop_token_ids", Value::Str(stops)));
    properties.extend(channel_marks(template, &special)?);
    properties.extend(agent_properties(template)?);
    properties.extend(parts::vision_properties(&root, &processor, &special)?);
    let draft_properties = match &draft_config { Some(c) => parts::draft_properties(c)?, None => vec![] };

    let config = build_execution_hints_binary(&text_hints(text)?)?;
    let tokenizer = crate::htf::build_htf(o.model)?;
    ensure!(tokenizer.len() > 64, "falta el tokenizer");
    let base_id = crate::base_id::compute(o.model)?;

    let mut md = Metadata::default();
    let mut inexact = 0u64;
    let mut builder = Builder::create(o.out)?;
    let resource = |id, kind, required, name: &str, (at, hash): (u64, [u8; 16]), size: usize| Component {
        id, kind, required, name: name.into(), payload_offset: at, payload_size: size as u64, alignment: 4096, weight_bytes: 0,
        memory: None, first_tensor: 0, tensor_count: 0, depends_on: None, composite: [0; 16], bytes_hash: hash };
    write_tensors(&mut builder, &mut md, &reader, &texts, (1, kind::TEXT, "texto"), &mut inexact)?;
    let mut write = |bytes: &[u8]| builder.payload(bytes.len() as u64, 4096, |w| { w.write_all(bytes)?; Ok(()) });
    let (tok, cfg, tpl) = (write(&tokenizer)?, write(&config)?, write(&template_bytes)?);
    for mut c in [resource(2, kind::TOKENIZER, true, "tokenizer HTF3", tok, tokenizer.len()),
                  resource(3, kind::CONFIG, true, "configuración TNIH", cfg, config.len()),
                  resource(4, kind::TEMPLATE, false, "chat_template.jinja", tpl, template_bytes.len())] {
        c.first_tensor = md.tensors.len() as u32;
        md.components.push(c);
    }
    write_tensors(&mut builder, &mut md, &reader, &vision, (5, kind::VISION, "visión Muse Glimmer"), &mut inexact)?;
    if let Some(r) = &draft_reader {
        write_tensors(&mut builder, &mut md, r, &draft, (6, kind::DRAFT, "borrador DFlash-2"), &mut inexact)?;
    }
    for (key, value) in properties { md.properties.push((3, Property { key: key.into(), value })); }
    for (key, value) in draft_properties { md.properties.push((6, Property { key: key.into(), value })); }
    crate::sampling::push(&mut md, 3, o.model)?;
    for i in 0..md.components.len() { md.components[i].composite = md.composite(&md.components[i]); }

    let identity = md.identity();
    let mut params = vec![
        Property { key: "family".into(), value: Value::Str("muse_glimmer".into()) },
        Property { key: "weights".into(), value: Value::Str("INT4 as published, codes, scales and offsets copied unchanged".into()) },
        Property { key: "fp16_inexact_values".into(), value: Value::Int(inexact as i64) },
        Property { key: "base_id".into(), value: Value::Str(base_id) },
    ];
    if let Some(d) = o.draft { params.push(Property { key: "draft_base_id".into(), value: Value::Str(crate::base_id::compute(d)?) }); }
    if let Ok(r) = std::fs::read_to_string(o.model.join("REVISION")) { params.push(Property { key: "revision".into(), value: Value::Str(r.trim().into()) }); }
    md.provenance.push(Step { kind: step::CONVERT, state: step::COMPLETE, tool: "hnf10 convert".into(),
        version: env!("CARGO_PKG_VERSION").into(), commit: o.commit.into(), input: [0; 16], output: identity,
        calibration: String::new(), touched: vec![], params });
    builder.finish(md)?;

    let opened = open(o.out)?;
    ensure!(opened.header.identity == identity, "identidad distinta al reabrir");
    let bad = verify_tensors(o.out, &opened.metadata)?;
    ensure!(bad.is_empty(), "tensores que no cuadran: {bad:?}");
    Ok(identity)
}

/// Escribe los tensores de un componente, cada uno alineado, y los añade con él a los metadatos.
fn write_tensors(builder: &mut Builder, md: &mut Metadata, reader: &SafetensorReader, items: &[Item],
                 (id, kind, name): (u32, u32, &str), inexact: &mut u64) -> Result<()> {
    let mut layout = Vec::with_capacity(items.len());
    let mut end = 0u64;
    for t in items { let at = align_up(end, TENSOR_ALIGN); layout.push(at); end = at + t.bytes(); }
    let mut hashes = Vec::with_capacity(items.len());
    let (at, _) = builder.payload(end, 4096, |w| {
        let mut written = 0u64;
        for (t, &at) in items.iter().zip(&layout) {
            w.write_all(&vec![0u8; (at - written) as usize])?;
            let mut hashing = Hashing { inner: &mut *w, state: xxhash_rust::xxh3::Xxh3::new(), written: 0 };
            let (source, n) = parts::write(&mut hashing, reader, t)?;
            *inexact += n;
            ensure!(hashing.written == t.bytes(), "{}: {} bytes escritos, {} previstos", t.canonical, hashing.written, t.bytes());
            hashes.push((hashing.state.digest128().to_le_bytes(), source));
            written = at + t.bytes();
        }
        Ok(())
    })?;
    let first = md.tensors.len() as u32;
    for (i, t) in items.iter().enumerate() {
        md.tensors.push(Tensor { name: t.canonical.clone(), component: id, layer: t.layer, dtype: t.packing.dtype().into(),
            shape: t.shape.iter().map(|&d| d as u64).collect(), logical_last: *t.shape.last().unwrap() as u64,
            offset: at + layout[i], size: t.bytes(), experts: 0, hash: hashes[i].0, source: t.sources[0].clone(), source_hash: hashes[i].1 });
    }
    md.components.push(Component { id, kind, required: id == 1, name: name.into(), payload_offset: at, payload_size: end, alignment: 4096,
        weight_bytes: items.iter().map(Item::bytes).sum(), memory: None, first_tensor: first, tensor_count: items.len() as u32,
        depends_on: (id != 1).then_some(1), composite: [0; 16], bytes_hash: [0; 16] });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_names() {
        let at = |m: &str| map_text(m).unwrap();
        assert_eq!(at("model.language_model.layers.7.self_attn.gate_proj"), ("text.layer7.attn.gate.weight".into(), 7));
        assert_eq!(at("model.language_model.layers.7.mlp.gate_proj"), ("text.layer7.mlp.gate.weight".into(), 7));
        assert_eq!(at("model.language_model.layers.0.post_attention_layernorm").0, "text.layer0.ln_attn_post.weight");
        assert_eq!(at("lm_head"), ("text.lm_head.weight".into(), -1));
        assert!(map_text("model.language_model.layers.0.otra").is_none());
    }

    #[test]
    fn layer_letters_are_checked() {
        let names = [("sliding_attention", 's'), ("full_attention", 'g')];
        assert_eq!(letters(&json!(["sliding_attention", "full_attention"]), 2, names).unwrap(), "sg");
        assert!(letters(&json!(["sliding_attention"]), 2, names).is_err());
        assert!(letters(&json!(["otra", "full_attention"]), 2, names).is_err());
    }

    #[test]
    fn trained_quantization_is_checked() {
        let formula = "span = where(high - low > 0, high - low, abs(high)); scale = fp16(max(span / 15.0, 2^-24)); offset = fp16(low / scale); \
            q = rtne(x / scale - offset).clamp(0, 15); dequant = (q + offset) * scale";
        let mut spec = json!({"kv_cache": {"format": "fractional_q4", "group_size": 32, "layer_indices": [1, 3], "formula": formula},
            "activations": {"format": "int8", "granularity": "dynamic_per_token", "symmetry": "symmetric"}});
        assert_eq!(trained_quantization(&spec, "sgsg").unwrap()[1], ("kv_quant_group", Value::Int(32)));
        assert!(trained_quantization(&spec, "sggs").is_err());
        spec["kv_cache"]["formula"] = json!("otra");
        assert!(trained_quantization(&spec, "sgsg").is_err());
    }

    #[test]
    fn agent_properties_come_from_the_template() {
        let template = "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}\
            {%- set reasoning_effort_map = {'low': 8, 'high': 256, 'xhigh': 512} -%}<atem:function_calls><atem:invoke name=\"\
            <atem:parameter name=\" one tool call per message <tool_output name=\"";
        let p = agent_properties(template).unwrap();
        assert_eq!(p[0], ("reasoning_efforts", Value::Str("low=8,high=256,xhigh=512".into())));
        assert_eq!(p[1], ("reasoning_effort_default", Value::Str("xhigh".into())));
        assert_eq!(p[2], ("agent_reasoning_effort", Value::Str("high".into())));
        assert!(agent_properties(&template.replace("'high': 256, ", "")).is_err());
        assert!(agent_properties(&template.replace("<atem:invoke", "<invoke")).is_err());
    }
}
