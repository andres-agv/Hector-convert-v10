//! Conversión de Qwen-Image-2.1 (diffusers, `QwenImage21Pipeline`; «hex-image» en el ecosistema)
//! a HNFv10: generación y edición de imagen.
//!
//! | carpeta | componente | qué es |
//! |---|---|---|
//! | `text_encoder/` (Qwen3-VL, texto) | TEXT `text.*` | el codificador del prompt: las 36 capas, sin norma final ni cabeza |
//! | `text_encoder/` (Qwen3-VL, visión) | VISION `vision.*` | la torre de visión, para las fotos de referencia (nombres de Qwen3.5 más `vision.deepstackN.*`) |
//! | `transformer/` (`QwenImage21Transformer2DModel`) | DIFFUSION `dit.*` | el transformer de difusión |
//! | `vae/` (`AutoencoderKLQwenImage21`) | AUTOENCODER `vae.*` | codificador y decodificador de imagen (RGBA) |
//!
//! más el tokenizer, la configuración TNIH del codificador y la plantilla (`processor/`).
//!
//! **Codificador.** El pipeline no usa la plantilla Jinja: escribe el prompt en crudo con un
//! system fijo, toma la salida de la última capa *antes* de la norma final y quita los tokens del
//! system. La plantilla y el system van en propiedades (`image_prompt_*`). Las capas del texto
//! llevan los nombres canónicos de siempre (`attn.q_proj`, `ln_attn_in`…); la torre de visión, los
//! de la de Qwen3.5 (`vision.layerN.*`, `vision.patch_embed` aplanado a lineal, `vision.merger.*`)
//! más los fusionadores del deepstack (`vision.deepstackN.{norm,fc1,fc2}`).
//!
//! **DiT.** Nombres canónicos:
//!
//! | checkpoint | canónico |
//! |---|---|
//! | `img_in`, `proj_out`, `norm_out.linear` | `dit.img_in`, `dit.proj_out`, `dit.norm_out` (solo escala) |
//! | `txt_in.text_norm`, `txt_in.in_layer`, `txt_in.out_layer` | `dit.txt_norm` (peso centrado en cero), `dit.txt_in`, `dit.txt_out` |
//! | `time_text_embed.timestep_embedder.linear_{1,2}` | `dit.time.linear_{1,2}` |
//! | `modulation.1` | `dit.modulation` (escala 1, puerta 1, escala 2, puerta 2, compartida) |
//! | `transformer_blocks.N.attn.to_{q,k,v}`, `to_out.0`, `norm_{q,k}` | `dit.blockN.{q,k,v,o,q_norm,k_norm}` |
//! | `transformer_blocks.N.img_mlp.{gate_layer,proj,out}` | `dit.blockN.{mlp_gate,mlp_up,mlp_down}` |
//!
//! **VAE.** `vae.` más el nombre del checkpoint; las convoluciones guardan su forma
//! `[salida, entrada, kh, kw]` y las normas RMS su `gamma`. Va en FP16 entero.
//!
//! Lo que el motor necesita y no está en los tensores va en propiedades (`image_family` =
//! `qimage21`, `dit_*`, `vae_*`, `image_*`, `vision_*`, `text_*`), ver docs/HNFV10.md §19.
use crate::file::{open, verify_tensors, Builder};
use crate::format::align_up;
use crate::hints::binary::build_execution_hints_binary;
use crate::metadata::{kind, step, Component, Metadata, Property, Step, Tensor, Value};
use crate::qwen35::{emit, stored_bytes, Change, Hashing, Planned, TENSOR_ALIGN};
use crate::SafetensorReader;
use anyhow::{bail, ensure, Context, Result};
use serde_json::json;
use std::path::Path;

/// El system que el pipeline pone delante del prompt (`sys_prompt`); sus tokens se quitan de la
/// salida del codificador.
pub const SYSTEM: &str = "Comprehend and analyze the provided prompt.";

pub struct Options<'a> {
    pub model: &'a Path,
    pub out: &'a Path,
    pub commit: &'a str,
    pub levels: Levels,
}

/// El escalón de cada grupo. `text`: embedding y lineales del codificador de texto; `dit`: las
/// lineales de los bloques del DiT; `io`: las de fuera de los bloques. La torre de visión, el VAE,
/// las normas y `img_in` (64 columnas) van siempre en FP16.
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
                other => bail!("escalón desconocido: {other} (fp16, hq8, hq52 o hq44)"),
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
        let level = if !matrix || canonical.starts_with("vae.") || canonical.starts_with("vision.") || canonical == "dit.img_in.weight" {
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

/// Nombre canónico de un tensor del codificador de texto y su capa, o `None` si no es del texto.
pub fn map_text(name: &str) -> Option<(String, i32)> {
    let rest = name.strip_prefix("model.language_model.")?;
    if rest == "embed_tokens.weight" { return Some(("text.token_embedding.weight".into(), -1)); }
    let (index, part) = rest.strip_prefix("layers.")?.split_once('.')?;
    let layer: usize = index.parse().ok()?;
    let part = match part {
        "input_layernorm.weight" => "ln_attn_in.weight",
        "post_attention_layernorm.weight" => "ln_attn_out.weight",
        "self_attn.q_proj.weight" => "attn.q_proj.weight",
        "self_attn.k_proj.weight" => "attn.k_proj.weight",
        "self_attn.v_proj.weight" => "attn.v_proj.weight",
        "self_attn.o_proj.weight" => "attn.o_proj.weight",
        "self_attn.q_norm.weight" => "attn.q_norm.weight",
        "self_attn.k_norm.weight" => "attn.k_norm.weight",
        "mlp.gate_proj.weight" => "mlp.gate.weight",
        "mlp.up_proj.weight" => "mlp.up.weight",
        "mlp.down_proj.weight" => "mlp.down.weight",
        _ => return None,
    };
    Some((format!("text.layer{layer}.{part}"), layer as i32))
}

/// La torre de visión, con los nombres de la de Qwen3.5 (`qwen35::map_vision`: el motor ya la
/// conoce) más los fusionadores del deepstack: `deepstack_merger_list.N.{norm,linear_fc1,linear_fc2}`
/// → `vision.deepstackN.{norm,fc1,fc2}`.
pub fn map_vision(name: &str) -> Option<(String, i32)> {
    if let Some(mapped) = crate::qwen35::map_vision(name) { return Some(mapped); }
    let rest = name.strip_prefix("model.visual.deepstack_merger_list.")?;
    let (index, part) = rest.split_once('.')?;
    let index: usize = index.parse().ok()?;
    let (part, kind) = part.rsplit_once('.')?;
    let part = match part { "norm" => "norm", "linear_fc1" => "fc1", "linear_fc2" => "fc2", _ => return None };
    Some((format!("vision.deepstack{index}.{part}.{kind}"), -1))
}

/// Lo del codificador que se deja fuera a propósito: la norma final (el pipeline toma la salida
/// de antes) y la cabeza.
fn text_skipped(name: &str) -> bool {
    name == "model.language_model.norm.weight" || name == "lm_head.weight"
}

/// Nombre canónico de un tensor del DiT y su capa.
pub fn map_dit(name: &str) -> Option<(String, i32)> {
    let global = |canonical: &str| Some((format!("dit.{canonical}.weight"), -1));
    match name {
        "img_in.weight" => return global("img_in"),
        "proj_out.weight" => return global("proj_out"),
        "norm_out.linear.weight" => return global("norm_out"),
        "txt_in.text_norm.weight" => return global("txt_norm"),
        "txt_in.in_layer.weight" => return global("txt_in"),
        "txt_in.out_layer.weight" => return global("txt_out"),
        "time_text_embed.timestep_embedder.linear_1.weight" => return global("time.linear_1"),
        "time_text_embed.timestep_embedder.linear_2.weight" => return global("time.linear_2"),
        "modulation.1.weight" => return global("modulation"),
        _ => {}
    }
    let (index, part) = name.strip_prefix("transformer_blocks.")?.split_once('.')?;
    let block: usize = index.parse().ok()?;
    let part = match part {
        "attn.to_q.weight" => "q", "attn.to_k.weight" => "k", "attn.to_v.weight" => "v", "attn.to_out.0.weight" => "o",
        "attn.norm_q.weight" => "q_norm", "attn.norm_k.weight" => "k_norm",
        "img_mlp.gate_layer.weight" => "mlp_gate", "img_mlp.proj.weight" => "mlp_up", "img_mlp.out.weight" => "mlp_down",
        _ => return None,
    };
    Some((format!("dit.block{block}.{part}.weight"), block as i32))
}

/// Tensores que tiene que haber: el texto trae el embedding y 11 por capa; el DiT, 9 de fuera de
/// los bloques y 9 por bloque.
pub fn expected_text(layers: usize) -> usize { 1 + 11 * layers }
pub fn expected_dit(blocks: usize) -> usize { 9 + 9 * blocks }

fn write_payload(builder: &mut Builder, plan: &[Planned], reader: &SafetensorReader, inexact: &mut u64)
    -> Result<(u64, u64, Vec<u64>, Vec<([u8; 16], u64)>)> {
    let mut layout = Vec::with_capacity(plan.len());
    let mut end = 0u64;
    for t in plan { let at = align_up(end, TENSOR_ALIGN); layout.push(at); end = at + t.bytes; }
    let mut hashes = Vec::with_capacity(plan.len());
    let (at, _) = builder.payload(end, 4096, |w| {
        let mut written = 0u64;
        for (t, &at) in plan.iter().zip(&layout) {
            w.write_all(&vec![0u8; (at - written) as usize])?;
            let info = reader.tensor_info(&t.source).unwrap();
            let raw = reader.read_raw(&t.source)?;
            let mut hashing = Hashing { inner: &mut *w, state: xxhash_rust::xxh3::Xxh3::new(), written: 0 };
            *inexact += emit(&mut hashing, t, raw, &info.dtype, &[])?;
            ensure!(hashing.written == t.bytes, "{}: {} bytes escritos, {} previstos", t.canonical, hashing.written, t.bytes);
            hashes.push((hashing.state.digest128().to_le_bytes(), xxhash_rust::xxh3::xxh3_64(raw)));
            written = at + t.bytes;
        }
        Ok(())
    })?;
    Ok((at, end, layout, hashes))
}

fn planned(canonical: String, source: &str, layer: i32, shape: Vec<usize>, dtype: &'static str) -> Planned {
    let elements: u64 = shape.iter().map(|&d| d as u64).product();
    Planned { canonical, source: source.into(), layer, shape, change: Change::None, dtype, bytes: stored_bytes(dtype, elements), parts: vec![] }
}

/// La configuración TNIH del texto: un Qwen3 por el camino general del motor (`qwen2`), sin norma
/// final ni cabeza. El RoPE 3D de Qwen3-VL es el 1D normal mientras no haya imágenes.
fn text_hints(text: &serde_json::Value, vocab: usize) -> Result<serde_json::Value> {
    let field = |key: &str| text[key].as_u64().with_context(|| format!("falta {key}"));
    Ok(json!({
        "arch": "qwen2", "dtype": "fp16",
        "num_hidden_layers": field("num_hidden_layers")?, "hidden_size": field("hidden_size")?,
        "intermediate_size": field("intermediate_size")?, "vocab_size": vocab,
        "num_attention_heads": field("num_attention_heads")?, "num_key_value_heads": field("num_key_value_heads")?,
        "head_dim": field("head_dim")?, "attention_type": "gqa", "attention_bias": false,
        "qkv_layout": "separate", "use_qk_norm": true, "parallel_attention": false, "kv_layout": "BHSD",
        "mlp_type": "swiglu", "mlp_activation": "silu", "mlp_bias": false,
        "norm_type": "rmsnorm", "norm_bias": false, "rms_norm_eps": text["rms_norm_eps"].as_f64().context("falta rms_norm_eps")?,
        "pre_norm": true, "final_norm": false,
        "rope_type": "default", "rope_theta": text["rope_theta"].as_f64().context("falta rope_theta")?,
        "partial_rotary_factor": 1.0, "rope_dim": field("head_dim")?, "rope_partial": false, "rope_interleaved": false,
        "tie_word_embeddings": true, "embedding_bias": false, "lm_head_bias": false,
        "max_position_embeddings": field("max_position_embeddings")?,
        "moe_enabled": false,
        "supports_flash_attention": false, "supports_paged_attention": false, "supports_sdpa": false
    }))
}

/// El tokenizer HTF: `processor/` con `config.json` y `generation_config.json` del codificador.
fn tokenizer(model: &Path) -> Result<Vec<u8>> {
    let staging = std::env::temp_dir().join(format!("hnf10-qimage21-tokenizer-{}", std::process::id()));
    std::fs::create_dir_all(&staging)?;
    let built = (|| -> Result<Vec<u8>> {
        for name in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"] {
            let from = model.join("processor").join(name);
            if from.exists() { std::fs::copy(from, staging.join(name))?; }
        }
        for name in ["config.json", "generation_config.json"] {
            let from = model.join("text_encoder").join(name);
            if from.exists() { std::fs::copy(from, staging.join(name))?; }
        }
        crate::htf::build_htf(&staging)
    })();
    std::fs::remove_dir_all(&staging).ok();
    built
}

fn read_json(path: &Path) -> Result<serde_json::Value> {
    serde_json::from_slice(&std::fs::read(path).with_context(|| format!("falta {}", path.display()))?)
        .with_context(|| format!("{} no es JSON", path.display()))
}

/// ¿Es un checkpoint de Qwen-Image-2.1 en formato diffusers?
pub fn is_qimage21(model: &Path) -> bool {
    read_json(&model.join("model_index.json")).map_or(false, |m| m["_class_name"] == "QwenImage21Pipeline")
}

pub fn convert(o: &Options) -> Result<[u8; 16]> {
    ensure!(!o.out.exists(), "{} ya existe", o.out.display());
    let index = read_json(&o.model.join("model_index.json"))?;
    ensure!(index["_class_name"] == "QwenImage21Pipeline", "requiere un checkpoint de Qwen-Image-2.1 (QwenImage21Pipeline)");
    let encoder = read_json(&o.model.join("text_encoder/config.json"))?;
    ensure!(encoder["model_type"] == "qwen3_vl", "el codificador de Qwen-Image-2.1 que se conoce es un Qwen3-VL");
    let text = &encoder["text_config"];
    let vision = &encoder["vision_config"];
    let dit = read_json(&o.model.join("transformer/config.json"))?;
    ensure!(dit["_class_name"] == "QwenImage21Transformer2DModel", "transformer/ no es un QwenImage21Transformer2DModel");
    ensure!(dit["patch_size"].as_u64() == Some(1) && dit["causal_condition"] == true,
        "este DiT trae parches o no usa la modulación de t = 0 en el prefijo: la conversión no lo conoce");
    let vae = read_json(&o.model.join("vae/config.json"))?;
    ensure!(vae["_class_name"] == "AutoencoderKLQwenImage21", "vae/ no es un AutoencoderKLQwenImage21");
    ensure!(vae["is_residual"] == true && vae["attn_scales"].as_array().map_or(false, |a| a.is_empty()),
        "el VAE que se conoce es residual y sin atención fuera del bloque medio");
    let scheduler = read_json(&o.model.join("scheduler/scheduler_config.json"))?;
    ensure!(scheduler["_class_name"] == "FlowMatchEulerDiscreteScheduler" && scheduler["time_shift_type"] == "exponential",
        "el programador que se conoce es FlowMatchEulerDiscrete con desplazamiento exponencial");
    let sigmas = index["sample_sigmas"].as_array().context("model_index.json no trae sample_sigmas")?;
    let layers = text["num_hidden_layers"].as_u64().context("falta num_hidden_layers")? as usize;
    let blocks = dit["num_layers"].as_u64().context("falta num_layers")? as usize;

    let text_reader = SafetensorReader::from_folder(o.model.join("text_encoder"))?;
    let dit_reader = SafetensorReader::from_folder(o.model.join("transformer"))?;
    let vae_reader = SafetensorReader::from_folder(o.model.join("vae"))?;
    let check_dtype = |name: &str, dtype: &str| -> Result<()> {
        ensure!(["BF16", "F16", "F32"].contains(&dtype), "{name}: dtype {dtype} no admitido"); Ok(())
    };
    let (mut text_plan, mut vision_plan) = (Vec::new(), Vec::new());
    for (name, info) in text_reader.iter_tensors() {
        check_dtype(name, &info.dtype)?;
        if let Some((canonical, layer)) = map_text(name) {
            let dtype = o.levels.of(&canonical, &info.shape)?;
            text_plan.push(planned(canonical, name, layer, info.shape.clone(), dtype));
        } else if let Some((canonical, layer)) = map_vision(name) {
            // La convolución de parches [W, 3, 2, 16, 16] es una lineal sobre el parche aplanado.
            let shape: Vec<usize> = if canonical == "vision.patch_embed.weight" {
                vec![info.shape[0], info.shape[1..].iter().product()]
            } else { info.shape.clone() };
            vision_plan.push(planned(canonical, name, layer, shape, "fp16"));
        } else {
            ensure!(text_skipped(name), "{name}: tensor del codificador que esta conversión no conoce");
        }
    }
    let mut dit_plan = Vec::new();
    for (name, info) in dit_reader.iter_tensors() {
        let (canonical, layer) = map_dit(name).with_context(|| format!("{name}: tensor del DiT que esta conversión no conoce"))?;
        check_dtype(name, &info.dtype)?;
        let dtype = o.levels.of(&canonical, &info.shape)?;
        dit_plan.push(planned(canonical, name, layer, info.shape.clone(), dtype));
    }
    let mut vae_plan = Vec::new();
    for (name, info) in vae_reader.iter_tensors() {
        check_dtype(name, &info.dtype)?;
        vae_plan.push(planned(format!("vae.{name}"), name, -1, info.shape.clone(), "fp16"));
    }
    for plan in [&mut text_plan, &mut vision_plan, &mut dit_plan, &mut vae_plan] {
        plan.sort_by(|a, b| (a.layer, &a.canonical).cmp(&(b.layer, &b.canonical)));
    }
    ensure!(text_plan.len() == expected_text(layers), "{} tensores del texto y se esperaban {}", text_plan.len(), expected_text(layers));
    ensure!(dit_plan.len() == expected_dit(blocks), "{} tensores del DiT y se esperaban {}", dit_plan.len(), expected_dit(blocks));
    for i in 0..blocks {
        let count = dit_plan.iter().filter(|t| t.canonical.starts_with(&format!("dit.block{i}."))).count();
        ensure!(count == 9, "el bloque {i} trae {count} tensores y se esperaban 9");
    }
    let depth = vision["depth"].as_u64().context("falta vision depth")? as usize;
    let stacks = vision["deepstack_visual_indexes"].as_array().map_or(0, |a| a.len());
    ensure!(vision_plan.len() == 9 + 12 * depth + 6 * stacks, "{} tensores de visión y se esperaban {}", vision_plan.len(),
        9 + 12 * depth + 6 * stacks);
    ensure!(vae_plan.iter().any(|t| t.canonical.starts_with("vae.decoder.")) && vae_plan.iter().any(|t| t.canonical.starts_with("vae.encoder.")),
        "el VAE no trae codificador y decodificador");

    let embedding = text_plan.iter().find(|t| t.canonical == "text.token_embedding.weight").context("falta el embedding")?;
    let config = build_execution_hints_binary(&text_hints(text, embedding.shape[0])?)?;
    let tokenizer = tokenizer(o.model)?;
    ensure!(tokenizer.len() > 64, "falta el tokenizer");
    let template = std::fs::read(o.model.join("processor/chat_template.jinja")).ok();
    let base_id = crate::base_id::compute(&o.model.join("transformer"))?;

    let mut inexact = 0u64;
    let mut builder = Builder::create(o.out)?;
    let text_payload = write_payload(&mut builder, &text_plan, &text_reader, &mut inexact)?;
    let (tok_at, tok_hash) = builder.payload(tokenizer.len() as u64, 4096, |w| { w.write_all(&tokenizer)?; Ok(()) })?;
    let (cfg_at, cfg_hash) = builder.payload(config.len() as u64, 4096, |w| { w.write_all(&config)?; Ok(()) })?;
    let tpl = match &template {
        Some(bytes) => Some(builder.payload(bytes.len() as u64, 4096, |w| { w.write_all(bytes)?; Ok(()) })?),
        None => None,
    };
    let vision_payload = write_payload(&mut builder, &vision_plan, &text_reader, &mut inexact)?;
    let dit_payload = write_payload(&mut builder, &dit_plan, &dit_reader, &mut inexact)?;
    let vae_payload = write_payload(&mut builder, &vae_plan, &vae_reader, &mut inexact)?;

    let mut md = Metadata::default();
    let add = |md: &mut Metadata, id: u32, kind: u32, name: &str, depends_on: Option<u32>, plan: &[Planned],
                   (at, size, layout, hashes): &(u64, u64, Vec<u64>, Vec<([u8; 16], u64)>)| {
        let first = md.tensors.len() as u32;
        for (i, t) in plan.iter().enumerate() {
            md.tensors.push(Tensor { name: t.canonical.clone(), component: id, layer: t.layer, dtype: t.dtype.into(),
                shape: t.shape.iter().map(|&d| d as u64).collect(), logical_last: *t.shape.last().unwrap_or(&1) as u64,
                offset: at + layout[i], size: t.bytes, experts: 0, hash: hashes[i].0, source: t.source.clone(),
                source_hash: hashes[i].1 });
        }
        md.components.push(Component { id, kind, required: kind != kind::VISION, name: name.into(), payload_offset: *at,
            payload_size: *size, alignment: 4096, weight_bytes: plan.iter().map(|t| t.bytes).sum(), memory: None,
            first_tensor: first, tensor_count: plan.len() as u32, depends_on, composite: [0; 16], bytes_hash: [0; 16] });
    };
    add(&mut md, 1, kind::TEXT, "codificador Qwen3-VL (texto)", None, &text_plan, &text_payload);
    let n = md.tensors.len() as u32;
    let blob = |id, kind, required, name: &str, offset, size: usize, hash| Component {
        id, kind, required, name: name.into(), payload_offset: offset, payload_size: size as u64, alignment: 4096,
        weight_bytes: 0, memory: None, first_tensor: n, tensor_count: 0, depends_on: None, composite: [0; 16], bytes_hash: hash };
    md.components.push(blob(2, kind::TOKENIZER, true, "tokenizer HTF3", tok_at, tokenizer.len(), tok_hash));
    md.components.push(blob(3, kind::CONFIG, true, "configuración TNIH", cfg_at, config.len(), cfg_hash));
    if let (Some((at, hash)), Some(bytes)) = (tpl, &template) {
        md.components.push(blob(4, kind::TEMPLATE, false, "chat_template.jinja", at, bytes.len(), hash));
    }
    add(&mut md, 5, kind::DIFFUSION, "difusión Qwen-Image-2.1", Some(1), &dit_plan, &dit_payload);
    add(&mut md, 6, kind::AUTOENCODER, "autoencoder Qwen-Image-2.1", None, &vae_plan, &vae_payload);
    add(&mut md, 7, kind::VISION, "visión Qwen3-VL", Some(1), &vision_plan, &vision_payload);

    let int = |from: &serde_json::Value, key: &str| -> Result<Value> {
        Ok(Value::Int(from[key].as_i64().with_context(|| format!("falta {key}"))?))
    };
    let real = |from: &serde_json::Value, key: &str| -> Result<Value> {
        Ok(Value::Real(from[key].as_f64().with_context(|| format!("falta {key}"))?))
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
    let mlp_ratio = dit["mlp_ratio"].as_u64().context("falta mlp_ratio")?;
    let system = format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n");
    let mut properties: Vec<(&str, Value)> = vec![
        ("image_family", Value::Str("qimage21".into())),
        // El prompt: plantilla en crudo con `{}` donde va el texto; se quitan los tokens del system.
        ("image_prompt_system", Value::Str(system.clone())),
        ("image_prompt_t2i", Value::Str(format!("{system}<|im_start|>user\n{{}}<|im_end|>\n<|im_start|>assistant\n"))),
        ("image_prompt_ti2i", Value::Str(format!(
            "{system}<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|>{{}}<|im_end|>\n<|im_start|>assistant\n"))),
        ("text_image_token_id", int(&encoder, "image_token_id")?),
        ("text_vision_start_id", int(&encoder, "vision_start_token_id")?),
        ("text_vision_end_id", int(&encoder, "vision_end_token_id")?),
        ("text_mrope_section", listed(&text["rope_scaling"], "mrope_section")?),
        ("dit_layers", Value::Int(blocks as i64)),
        ("dit_heads", Value::Int(heads as i64)),
        ("dit_head_dim", Value::Int(head_dim as i64)),
        ("dit_mlp_hidden", Value::Int((heads * head_dim * mlp_ratio) as i64)),
        ("dit_in_channels", int(&dit, "in_channels")?),
        ("dit_context_dim", int(&dit, "context_in_dim")?),
        ("dit_time_channels", Value::Int(256)),
        ("dit_rope_axes", listed(&dit, "axes_dims_rope")?),
        ("dit_rope_theta", Value::Real(10000.0)),
        ("dit_norm_eps", real(&dit, "eps")?),
        // Sigmas fijos del pipeline (el Turbo: 8 pasos) con el desplazamiento exponencial de mu,
        // que es una recta en los tokens de imagen (calculate_shift). Sin CFG.
        ("image_schedule", Value::Str("qimage21".into())),
        ("image_sample_sigmas", Value::Str(sigmas.iter().map(|v| v.as_f64().map(|x| x.to_string()).context("sample_sigmas"))
            .collect::<Result<Vec<_>>>()?.join(","))),
        ("image_default_steps", Value::Int(sigmas.len() as i64)),
        ("image_base_seq_len", int(&scheduler, "base_image_seq_len")?),
        ("image_max_seq_len", int(&scheduler, "max_image_seq_len")?),
        ("image_base_shift", real(&scheduler, "base_shift")?),
        ("image_max_shift", real(&scheduler, "max_shift")?),
        ("image_train_timesteps", int(&scheduler, "num_train_timesteps")?),
        ("image_output_resolution", Value::Int(1024)),
        ("image_size_multiple", Value::Int(32)),
        ("vae_latent_channels", int(&vae, "z_dim")?),
        ("vae_base_dim", int(&vae, "base_dim")?),
        ("vae_decoder_base_dim", int(&vae, "decoder_base_dim")?),
        ("vae_dim_mult", listed(&vae, "dim_mult")?),
        ("vae_res_blocks", int(&vae, "num_res_blocks")?),
        ("vae_temporal_downsample", listed(&vae, "temperal_downsample")?),
        ("vae_in_channels", int(&vae, "in_channels")?),
        ("vae_out_channels", int(&vae, "out_channels")?),
        ("vae_scale", int(&vae, "scale_factor_spatial")?),
        ("vae_latents_mean", listed(&vae, "latents_mean")?),
        ("vae_latents_std", listed(&vae, "latents_std")?),
        ("vision_depth", int(vision, "depth")?),
        ("vision_hidden", int(vision, "hidden_size")?),
        ("vision_heads", int(vision, "num_heads")?),
        ("vision_intermediate", int(vision, "intermediate_size")?),
        ("vision_patch", int(vision, "patch_size")?),
        ("vision_temporal_patch", int(vision, "temporal_patch_size")?),
        ("vision_merge", int(vision, "spatial_merge_size")?),
        ("vision_position_embeddings", int(vision, "num_position_embeddings")?),
        ("vision_out_hidden", int(vision, "out_hidden_size")?),
        ("vision_deepstack", listed(vision, "deepstack_visual_indexes")?),
    ];
    if let Some(eps) = vision["layer_norm_eps"].as_f64() { properties.push(("vision_norm_eps", Value::Real(eps))); }
    for (key, value) in properties.drain(..) {
        md.properties.push((3, Property { key: key.into(), value }));
    }
    for i in 0..md.components.len() { md.components[i].composite = md.composite(&md.components[i]); }

    let identity = md.identity();
    md.provenance.push(Step { kind: step::CONVERT, state: step::COMPLETE, tool: "hnf10 convert".into(),
        version: env!("CARGO_PKG_VERSION").into(), commit: o.commit.into(), input: [0; 16], output: identity,
        calibration: String::new(), touched: vec![], params: vec![
            Property { key: "family".into(), value: Value::Str("qimage21".into()) },
            Property { key: "profile".into(), value: Value::Str(o.levels.describe()) },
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
    fn text_and_vision_names() {
        assert_eq!(map_text("model.language_model.embed_tokens.weight"), Some(("text.token_embedding.weight".into(), -1)));
        assert_eq!(map_text("model.language_model.layers.35.self_attn.k_norm.weight"), Some(("text.layer35.attn.k_norm.weight".into(), 35)));
        assert_eq!(map_text("model.language_model.layers.0.mlp.down_proj.weight"), Some(("text.layer0.mlp.down.weight".into(), 0)));
        assert!(map_text("model.language_model.norm.weight").is_none() && text_skipped("model.language_model.norm.weight"));
        assert_eq!(map_vision("model.visual.blocks.26.attn.qkv.weight"), Some(("vision.layer26.attn.qkv.weight".into(), 26)));
        assert_eq!(map_vision("model.visual.deepstack_merger_list.1.norm.bias"), Some(("vision.deepstack1.norm.bias".into(), -1)));
        assert_eq!(map_vision("model.visual.deepstack_merger_list.2.linear_fc2.weight"), Some(("vision.deepstack2.fc2.weight".into(), -1)));
        assert!(map_vision("model.visual.deepstack_merger_list.0.mystery.weight").is_none());
        assert!(map_vision("lm_head.weight").is_none() && text_skipped("lm_head.weight"));
    }

    #[test]
    fn dit_names_and_layers() {
        assert_eq!(map_dit("transformer_blocks.31.attn.to_out.0.weight"), Some(("dit.block31.o.weight".into(), 31)));
        assert_eq!(map_dit("transformer_blocks.2.img_mlp.gate_layer.weight"), Some(("dit.block2.mlp_gate.weight".into(), 2)));
        assert_eq!(map_dit("transformer_blocks.2.img_mlp.proj.weight"), Some(("dit.block2.mlp_up.weight".into(), 2)));
        assert_eq!(map_dit("modulation.1.weight"), Some(("dit.modulation.weight".into(), -1)));
        assert_eq!(map_dit("txt_in.text_norm.weight"), Some(("dit.txt_norm.weight".into(), -1)));
        assert!(map_dit("transformer_blocks.0.attn.mystery.weight").is_none());
        assert_eq!(expected_dit(32), 297);
    }

    #[test]
    fn levels_keep_vision_vae_and_img_in_in_fp16() {
        let l = Levels::parse("todo=hq8,dit=hq44").unwrap();
        assert_eq!(l.of("dit.block0.q.weight", &[4096, 4096]).unwrap(), "hq44");
        assert_eq!(l.of("dit.modulation.weight", &[16384, 4096]).unwrap(), "hq8");
        assert_eq!(l.of("dit.img_in.weight", &[4096, 64]).unwrap(), "fp16");
        assert_eq!(l.of("vision.blocks.0.attn.qkv.weight", &[3456, 1152]).unwrap(), "fp16");
        assert_eq!(l.of("text.layer0.attn.q_norm.weight", &[128]).unwrap(), "fp16");
    }
}
