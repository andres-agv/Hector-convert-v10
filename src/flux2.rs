//! Conversión de FLUX.2 [klein] (diffusers, `Flux2KleinPipeline`) a HNFv10: generación de imagen.
//!
//! El checkpoint trae tres modelos en carpetas propias y el HNF los guarda en tres componentes:
//!
//! | carpeta | componente | qué es |
//! |---|---|---|
//! | `text_encoder/` (Qwen3) | TEXT `text.*` | el codificador del prompt; solo las capas que se leen |
//! | `transformer/` (`Flux2Transformer2DModel`) | DIFFUSION `dit.*` | el transformer de difusión (DiT) |
//! | `vae/` (`AutoencoderKLFlux2`) | AUTOENCODER `vae.*` | codificador y decodificador de imagen |
//!
//! más el tokenizer, la configuración TNIH del codificador y la plantilla del chat (`tokenizer/`).
//!
//! **Codificador.** El pipeline mete el prompt en la plantilla (turno `user`, sin razonar),
//! rellena hasta 512 tokens y toma los estados ocultos tras las capas 9, 18 y 27, concatenados.
//! Del Qwen3-4B solo hacen falta las 27 primeras capas: las demás, la norma final y la cabeza
//! se dejan fuera. Es un Qwen3 normal (normas sin el `1 +` de Qwen3.5), con los nombres canónicos
//! de siempre (`attn.q_proj`, `ln_attn_in`, `mlp.gate`…).
//!
//! **DiT.** Nombres canónicos:
//!
//! | checkpoint | canónico |
//! |---|---|
//! | `x_embedder`, `context_embedder`, `proj_out` | `dit.x_embedder`, `dit.context_embedder`, `dit.proj_out` |
//! | `time_guidance_embed.timestep_embedder.linear_{1,2}` | `dit.time.linear_{1,2}` |
//! | `double_stream_modulation_{img,txt}.linear`, `single_stream_modulation.linear` | `dit.mod_img`, `dit.mod_txt`, `dit.mod_single` |
//! | `norm_out.linear` | `dit.norm_out` (escala y luego desplazamiento) |
//! | `transformer_blocks.N.attn.to_{q,k,v}`, `to_out.0`, `norm_{q,k}` | `dit.doubleN.img.{q,k,v,o,q_norm,k_norm}` |
//! | `transformer_blocks.N.attn.add_{q,k,v}_proj`, `to_add_out`, `norm_added_{q,k}` | `dit.doubleN.txt.{q,k,v,o,q_norm,k_norm}` |
//! | `transformer_blocks.N.ff.linear_{in,out}`, `ff_context.*` | `dit.doubleN.img.ff_{in,out}`, `txt.ff_{in,out}` |
//! | `single_transformer_blocks.N.attn.to_qkv_mlp_proj`, `to_out`, `norm_{q,k}` | `dit.singleN.qkv_mlp`, `out`, `q_norm`, `k_norm` |
//!
//! La capa de un bloque doble es su índice; la de uno simple, el número de dobles más el suyo.
//! `ff_in` y `qkv_mlp` llevan la SwiGLU de mitades (puerta primero) tal como vienen.
//!
//! **VAE.** `vae.` más el nombre del checkpoint (`to_out.0` pasa a `to_out`); las convoluciones
//! guardan su forma `[salida, entrada, kh, kw]`. Va en FP16 entero: son 84M de parámetros.
//!
//! Lo que el motor necesita y no está en los tensores va en propiedades (`image_family`, `dit_*`,
//! `vae_*`, `image_*`, `text_hidden_layers`, `text_max_tokens`), ver docs/HNFV10.md §10.
use crate::file::{open, verify_tensors, Builder};
use crate::format::align_up;
use crate::hints::binary::build_execution_hints_binary;
use crate::metadata::{kind, step, Component, Metadata, Property, Step, Tensor, Value};
use crate::qwen35::{emit, stored_bytes, Change, Hashing, Planned, TENSOR_ALIGN};
use crate::SafetensorReader;
use anyhow::{bail, ensure, Context, Result};
use serde_json::json;
use std::path::Path;

/// Capas del codificador cuyos estados ocultos se concatenan (`hidden_states[k]` de HF, contando
/// el embedding como 0). Son las del pipeline (`text_encoder_out_layers`), no vienen en ninguna
/// configuración del checkpoint.
pub const TEXT_LAYERS: [usize; 3] = [9, 18, 27];
/// Tokens del prompt, con relleno (`max_sequence_length` del pipeline).
pub const TEXT_MAX_TOKENS: i64 = 512;

pub struct Options<'a> {
    pub model: &'a Path,
    pub out: &'a Path,
    pub commit: &'a str,
    pub levels: Levels,
}

/// El escalón de cada grupo. `text`: embedding y lineales del codificador; `dit`: las lineales de
/// los bloques del DiT; `io`: las de fuera de los bloques (embedders, tiempo, modulaciones y
/// salida). `x_embedder` (128 columnas) y las normas van siempre en FP16, y el VAE también.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Levels { pub text: &'static str, pub dit: &'static str, pub io: &'static str }

impl Levels {
    pub fn fp16() -> Self { Levels { text: "fp16", dit: "fp16", io: "fp16" } }

    /// `grupo=escalón` separados por comas, sobre FP16. Grupos: `text`, `dit`, `io` y `todo`.
    /// Escalones: `fp16`, `hq8`, `hq52`, `hq44` (y los nombres con K de antes).
    pub fn parse(spec: &str) -> Result<Self> {
        let mut levels = Levels::fp16();
        for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (group, level) = part.split_once('=').with_context(|| format!("«{part}»: se espera grupo=escalón"))?;
            let level = match crate::metadata::canonical_dtype(level).as_str() {
                "fp16" => "fp16", "hq8" => "hq8", "hq52" => "hq52", "hq44" | "hq44k" => crate::hqs::v4::DTYPE,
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

    /// El escalón de un tensor por su nombre canónico completo.
    fn of(&self, canonical: &str, shape: &[usize]) -> Result<&'static str> {
        let matrix = shape.len() == 2 && canonical.ends_with(".weight") && !canonical.contains("norm");
        let level = if !matrix || canonical.starts_with("vae.") || canonical == "dit.x_embedder.weight" {
            "fp16"
        } else if canonical.starts_with("text.") {
            self.text
        } else if canonical.starts_with("dit.double") || canonical.starts_with("dit.single") {
            self.dit
        } else {
            self.io
        };
        ensure!(level == "fp16" || shape[1] % 256 == 0, "{canonical}: {level} pide filas de un múltiplo de 256 y tiene {shape:?}");
        Ok(level)
    }
}

/// Nombre canónico de un tensor del codificador y su capa, o `None` si se deja fuera (capas que
/// no se leen, norma final). `keep` es el número de capas que se guardan.
pub fn map_text(name: &str, keep: usize) -> Option<(String, i32)> {
    let rest = name.strip_prefix("model.")?;
    if rest == "embed_tokens.weight" { return Some(("text.token_embedding.weight".into(), -1)); }
    let (index, part) = rest.strip_prefix("layers.")?.split_once('.')?;
    let layer: usize = index.parse().ok()?;
    if layer >= keep { return None; }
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

/// Lo del codificador que se deja fuera a propósito: la norma final, la cabeza y las capas de
/// después de la última que se lee.
fn text_skipped(name: &str, keep: usize) -> bool {
    if name == "model.norm.weight" || name == "lm_head.weight" { return true; }
    name.strip_prefix("model.layers.").and_then(|r| r.split_once('.')).and_then(|(i, _)| i.parse::<usize>().ok())
        .map_or(false, |layer| layer >= keep)
}

/// Nombre canónico de un tensor del DiT y su capa. `doubles` es el número de bloques dobles.
pub fn map_dit(name: &str, doubles: usize) -> Option<(String, i32)> {
    let global = |canonical: &str| Some((format!("dit.{canonical}.weight"), -1));
    match name {
        "x_embedder.weight" => return global("x_embedder"),
        "context_embedder.weight" => return global("context_embedder"),
        "proj_out.weight" => return global("proj_out"),
        "norm_out.linear.weight" => return global("norm_out"),
        "time_guidance_embed.timestep_embedder.linear_1.weight" => return global("time.linear_1"),
        "time_guidance_embed.timestep_embedder.linear_2.weight" => return global("time.linear_2"),
        "double_stream_modulation_img.linear.weight" => return global("mod_img"),
        "double_stream_modulation_txt.linear.weight" => return global("mod_txt"),
        "single_stream_modulation.linear.weight" => return global("mod_single"),
        _ => {}
    }
    if let Some(rest) = name.strip_prefix("transformer_blocks.") {
        let (index, part) = rest.split_once('.')?;
        let block: usize = index.parse().ok()?;
        let part = match part {
            "attn.to_q.weight" => "img.q", "attn.to_k.weight" => "img.k", "attn.to_v.weight" => "img.v",
            "attn.to_out.0.weight" => "img.o", "attn.norm_q.weight" => "img.q_norm", "attn.norm_k.weight" => "img.k_norm",
            "attn.add_q_proj.weight" => "txt.q", "attn.add_k_proj.weight" => "txt.k", "attn.add_v_proj.weight" => "txt.v",
            "attn.to_add_out.weight" => "txt.o", "attn.norm_added_q.weight" => "txt.q_norm",
            "attn.norm_added_k.weight" => "txt.k_norm",
            "ff.linear_in.weight" => "img.ff_in", "ff.linear_out.weight" => "img.ff_out",
            "ff_context.linear_in.weight" => "txt.ff_in", "ff_context.linear_out.weight" => "txt.ff_out",
            _ => return None,
        };
        return Some((format!("dit.double{block}.{part}.weight"), block as i32));
    }
    let (index, part) = name.strip_prefix("single_transformer_blocks.")?.split_once('.')?;
    let block: usize = index.parse().ok()?;
    let part = match part {
        "attn.to_qkv_mlp_proj.weight" => "qkv_mlp", "attn.to_out.weight" => "out",
        "attn.norm_q.weight" => "q_norm", "attn.norm_k.weight" => "k_norm",
        _ => return None,
    };
    Some((format!("dit.single{block}.{part}.weight"), (doubles + block) as i32))
}

/// Nombre canónico de un tensor del VAE, o `None` si no hace falta (el contador de la norma por
/// lotes).
pub fn map_vae(name: &str) -> Option<String> {
    if name == "bn.num_batches_tracked" { return None; }
    Some(format!("vae.{}", name.replace(".to_out.0.", ".to_out.")))
}

/// Tensores que tiene que haber: el codificador trae el embedding y 11 por capa; el DiT, 9 de
/// fuera de los bloques, 16 por bloque doble y 4 por bloque simple.
pub fn expected_text(keep: usize) -> usize { 1 + 11 * keep }
pub fn expected_dit(doubles: usize, singles: usize) -> usize { 9 + 16 * doubles + 4 * singles }

/// Un payload con los tensores de `plan` en orden. Devuelve dónde empieza, su tamaño, el offset
/// de cada tensor dentro de él y los hashes (del tensor escrito y del de origen).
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

/// La configuración TNIH del codificador: un Qwen3 por el camino general del motor (`qwen2`),
/// recortado a las capas que se leen y sin norma final ni cabeza.
fn text_hints(text: &serde_json::Value, keep: usize, vocab: usize) -> Result<serde_json::Value> {
    let field = |key: &str| text[key].as_u64().with_context(|| format!("falta {key}"));
    Ok(json!({
        "arch": "qwen2", "dtype": "fp16",
        "num_hidden_layers": keep, "hidden_size": field("hidden_size")?, "intermediate_size": field("intermediate_size")?,
        "vocab_size": vocab,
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

/// El tokenizer HTF: `tokenizer/` con `config.json` y `generation_config.json` del codificador,
/// que dicen los tokens de fin, juntados en una carpeta de paso.
fn tokenizer(model: &Path) -> Result<Vec<u8>> {
    let staging = std::env::temp_dir().join(format!("hnf10-flux2-tokenizer-{}", std::process::id()));
    std::fs::create_dir_all(&staging)?;
    let built = (|| -> Result<Vec<u8>> {
        for entry in std::fs::read_dir(model.join("tokenizer"))? {
            let path = entry?.path();
            if path.is_file() { std::fs::copy(&path, staging.join(path.file_name().unwrap()))?; }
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

/// El id del token de relleno del prompt (`pad_token` de `tokenizer_config.json`), buscado entre
/// los tokens añadidos de `tokenizer.json`. El pipeline rellena con él hasta 512 y esos rellenos
/// también entran al DiT, así que el motor tiene que usar el mismo.
fn pad_token_id(model: &Path) -> Result<i64> {
    let config = read_json(&model.join("tokenizer/tokenizer_config.json"))?;
    let pad = config["pad_token"].as_str().or_else(|| config["pad_token"]["content"].as_str()).context("falta pad_token")?;
    let tokenizer = read_json(&model.join("tokenizer/tokenizer.json"))?;
    let added = tokenizer["added_tokens"].as_array().context("tokenizer.json sin added_tokens")?;
    added.iter().find(|t| t["content"] == pad).and_then(|t| t["id"].as_i64())
        .or_else(|| tokenizer["model"]["vocab"][pad].as_i64())
        .with_context(|| format!("el token de relleno {pad} no está en el tokenizer"))
}

fn read_json(path: &Path) -> Result<serde_json::Value> {
    serde_json::from_slice(&std::fs::read(path).with_context(|| format!("falta {}", path.display()))?)
        .with_context(|| format!("{} no es JSON", path.display()))
}

/// ¿Es un checkpoint de FLUX.2 [klein] en formato diffusers?
pub fn is_flux2(model: &Path) -> bool {
    read_json(&model.join("model_index.json")).map_or(false, |m| m["_class_name"] == "Flux2KleinPipeline")
}

pub fn convert(o: &Options) -> Result<[u8; 16]> {
    ensure!(!o.out.exists(), "{} ya existe", o.out.display());
    let index = read_json(&o.model.join("model_index.json"))?;
    ensure!(index["_class_name"] == "Flux2KleinPipeline", "requiere un checkpoint de FLUX.2 [klein] (Flux2KleinPipeline)");
    let text = read_json(&o.model.join("text_encoder/config.json"))?;
    ensure!(text["model_type"] == "qwen3", "el codificador de FLUX.2 [klein] que se conoce es un Qwen3");
    let dit = read_json(&o.model.join("transformer/config.json"))?;
    ensure!(dit["_class_name"] == "Flux2Transformer2DModel", "transformer/ no es un Flux2Transformer2DModel");
    let vae = read_json(&o.model.join("vae/config.json"))?;
    ensure!(vae["_class_name"] == "AutoencoderKLFlux2", "vae/ no es un AutoencoderKLFlux2");
    let scheduler = read_json(&o.model.join("scheduler/scheduler_config.json"))?;
    ensure!(scheduler["_class_name"] == "FlowMatchEulerDiscreteScheduler", "el programador que se conoce es FlowMatchEulerDiscrete");
    let keep = *TEXT_LAYERS.iter().max().unwrap();
    ensure!(text["num_hidden_layers"].as_u64().unwrap_or(0) as usize >= keep, "el codificador tiene menos de {keep} capas");
    let doubles = dit["num_layers"].as_u64().context("falta num_layers")? as usize;
    let singles = dit["num_single_layers"].as_u64().context("falta num_single_layers")? as usize;
    ensure!(dit["patch_size"].as_u64() == Some(1) && dit["guidance_embeds"] == false && dit["out_channels"].is_null(),
        "este DiT trae parches, embedding de guía o canales de salida propios: la conversión no los conoce");

    // Los tres planes, cada uno con su lector.
    let text_reader = SafetensorReader::from_folder(o.model.join("text_encoder"))?;
    let dit_reader = SafetensorReader::from_folder(o.model.join("transformer"))?;
    let vae_reader = SafetensorReader::from_folder(o.model.join("vae"))?;
    let check_dtype = |name: &str, dtype: &str| -> Result<()> {
        ensure!(["BF16", "F16", "F32"].contains(&dtype), "{name}: dtype {dtype} no admitido"); Ok(())
    };
    let mut text_plan = Vec::new();
    for (name, info) in text_reader.iter_tensors() {
        let Some((canonical, layer)) = map_text(name, keep) else {
            ensure!(text_skipped(name, keep), "{name}: tensor del codificador que esta conversión no conoce");
            continue;
        };
        check_dtype(name, &info.dtype)?;
        let dtype = o.levels.of(&canonical, &info.shape)?;
        text_plan.push(planned(canonical, name, layer, info.shape.clone(), dtype));
    }
    let mut dit_plan = Vec::new();
    for (name, info) in dit_reader.iter_tensors() {
        let (canonical, layer) = map_dit(name, doubles).with_context(|| format!("{name}: tensor del DiT que esta conversión no conoce"))?;
        check_dtype(name, &info.dtype)?;
        let dtype = o.levels.of(&canonical, &info.shape)?;
        dit_plan.push(planned(canonical, name, layer, info.shape.clone(), dtype));
    }
    let mut vae_plan = Vec::new();
    for (name, info) in vae_reader.iter_tensors() {
        let Some(canonical) = map_vae(name) else { continue };
        check_dtype(name, &info.dtype)?;
        vae_plan.push(planned(canonical, name, -1, info.shape.clone(), "fp16"));
    }
    for plan in [&mut text_plan, &mut dit_plan, &mut vae_plan] {
        plan.sort_by(|a, b| (a.layer, &a.canonical).cmp(&(b.layer, &b.canonical)));
    }
    ensure!(text_plan.len() == expected_text(keep), "{} tensores del codificador y se esperaban {}", text_plan.len(), expected_text(keep));
    ensure!(dit_plan.len() == expected_dit(doubles, singles), "{} tensores del DiT y se esperaban {}",
        dit_plan.len(), expected_dit(doubles, singles));
    for (prefix, n, parts) in [("double", doubles, 16), ("single", singles, 4)] {
        for i in 0..n {
            let count = dit_plan.iter().filter(|t| t.canonical.starts_with(&format!("dit.{prefix}{i}."))).count();
            ensure!(count == parts, "el bloque {prefix} {i} trae {count} tensores y se esperaban {parts}");
        }
    }
    ensure!(vae_plan.iter().any(|t| t.canonical == "vae.bn.running_var") && vae_plan.iter().any(|t| t.canonical.starts_with("vae.decoder.")),
        "el VAE no trae el decodificador o la norma por lotes");

    let embedding = text_plan.iter().find(|t| t.canonical == "text.token_embedding.weight").context("falta el embedding")?;
    let config = build_execution_hints_binary(&text_hints(&text, keep, embedding.shape[0])?)?;
    let tokenizer = tokenizer(o.model)?;
    ensure!(tokenizer.len() > 64, "falta el tokenizer");
    let template = std::fs::read(o.model.join("tokenizer/chat_template.jinja")).ok();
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
        md.components.push(Component { id, kind, required: true, name: name.into(), payload_offset: *at, payload_size: *size,
            alignment: 4096, weight_bytes: plan.iter().map(|t| t.bytes).sum(), memory: None, first_tensor: first,
            tensor_count: plan.len() as u32, depends_on, composite: [0; 16], bytes_hash: [0; 16] });
    };
    add(&mut md, 1, kind::TEXT, "codificador Qwen3", None, &text_plan, &text_payload);
    let n = md.tensors.len() as u32;
    let blob = |id, kind, required, name: &str, offset, size: usize, hash| Component {
        id, kind, required, name: name.into(), payload_offset: offset, payload_size: size as u64, alignment: 4096,
        weight_bytes: 0, memory: None, first_tensor: n, tensor_count: 0, depends_on: None, composite: [0; 16], bytes_hash: hash };
    md.components.push(blob(2, kind::TOKENIZER, true, "tokenizer HTF3", tok_at, tokenizer.len(), tok_hash));
    md.components.push(blob(3, kind::CONFIG, true, "configuración TNIH", cfg_at, config.len(), cfg_hash));
    if let (Some((at, hash)), Some(bytes)) = (tpl, &template) {
        md.components.push(blob(4, kind::TEMPLATE, false, "chat_template.jinja", at, bytes.len(), hash));
    }
    add(&mut md, 5, kind::DIFFUSION, "difusión FLUX.2", Some(1), &dit_plan, &dit_payload);
    add(&mut md, 6, kind::AUTOENCODER, "autoencoder FLUX.2", None, &vae_plan, &vae_payload);

    // Lo que el motor necesita y no se ve en los tensores.
    let int = |from: &serde_json::Value, key: &str| -> Result<Value> {
        Ok(Value::Int(from[key].as_i64().with_context(|| format!("falta {key}"))?))
    };
    let real = |from: &serde_json::Value, key: &str| -> Result<Value> {
        Ok(Value::Real(from[key].as_f64().with_context(|| format!("falta {key}"))?))
    };
    let listed = |from: &serde_json::Value, key: &str| -> Result<Value> {
        let values = from[key].as_array().with_context(|| format!("falta {key}"))?;
        Ok(Value::Str(values.iter().map(|v| v.as_i64().map(|x| x.to_string()).context(key.to_string()))
            .collect::<Result<Vec<_>>>()?.join(",")))
    };
    let heads = dit["num_attention_heads"].as_u64().context("falta num_attention_heads")?;
    let head_dim = dit["attention_head_dim"].as_u64().context("falta attention_head_dim")?;
    let mlp_ratio = dit["mlp_ratio"].as_f64().context("falta mlp_ratio")?;
    let distilled = index["is_distilled"].as_bool().unwrap_or(false);
    let blocks = vae["block_out_channels"].as_array().context("falta block_out_channels")?.len();
    let mut properties: Vec<(&str, Value)> = vec![
        ("image_family", Value::Str("flux2".into())),
        ("text_hidden_layers", Value::Str(TEXT_LAYERS.map(|l| l.to_string()).join(","))),
        ("text_max_tokens", Value::Int(TEXT_MAX_TOKENS)),
        ("text_pad_token_id", Value::Int(pad_token_id(o.model)?)),
        ("dit_double_layers", Value::Int(doubles as i64)),
        ("dit_single_layers", Value::Int(singles as i64)),
        ("dit_heads", Value::Int(heads as i64)),
        ("dit_head_dim", Value::Int(head_dim as i64)),
        ("dit_mlp_hidden", Value::Int(((heads * head_dim) as f64 * mlp_ratio) as i64)),
        ("dit_in_channels", int(&dit, "in_channels")?),
        ("dit_context_dim", int(&dit, "joint_attention_dim")?),
        ("dit_time_channels", int(&dit, "timestep_guidance_channels")?),
        ("dit_rope_axes", listed(&dit, "axes_dims_rope")?),
        ("dit_rope_theta", real(&dit, "rope_theta")?),
        ("dit_norm_eps", real(&dit, "eps")?),
        // El pipeline: sigmas de 1 a 1/n con el desplazamiento exponencial de `mu`, que sale de
        // `compute_empirical_mu` (tokens de imagen y pasos); Euler de flujo. Destilado: sin CFG.
        ("image_schedule", Value::Str("flux2".into())),
        ("image_distilled", Value::Bool(distilled)),
        ("image_default_steps", Value::Int(if distilled { 4 } else { 50 })),
        ("image_train_timesteps", int(&scheduler, "num_train_timesteps")?),
        ("vae_latent_channels", int(&vae, "latent_channels")?),
        ("vae_block_channels", listed(&vae, "block_out_channels")?),
        ("vae_layers_per_block", int(&vae, "layers_per_block")?),
        ("vae_norm_groups", int(&vae, "norm_num_groups")?),
        ("vae_batch_norm_eps", real(&vae, "batch_norm_eps")?),
        ("vae_patch", Value::Int(vae["patch_size"][0].as_i64().context("falta patch_size")?)),
        ("vae_scale", Value::Int(1 << (blocks - 1))),
        ("vae_mid_attention", Value::Bool(vae["mid_block_add_attention"].as_bool().unwrap_or(true))),
    ];
    ensure!(scheduler["time_shift_type"] == "exponential" && scheduler["use_dynamic_shifting"] == true,
        "el programador no usa el desplazamiento exponencial dinámico que se conoce");
    // El codificador escribe el prompt como turno de usuario de la plantilla ChatML, sin razonar.
    for (key, value) in crate::qwen35::chat_marks(false, template.as_deref())? {
        properties.push((key, Value::Str(value.into())));
    }
    for (key, value) in properties {
        md.properties.push((3, Property { key: key.into(), value }));
    }
    for i in 0..md.components.len() { md.components[i].composite = md.composite(&md.components[i]); }

    let identity = md.identity();
    md.provenance.push(Step { kind: step::CONVERT, state: step::COMPLETE, tool: "hnf10 convert".into(),
        version: env!("CARGO_PKG_VERSION").into(), commit: o.commit.into(), input: [0; 16], output: identity,
        calibration: String::new(), touched: vec![], params: vec![
            Property { key: "family".into(), value: Value::Str("flux2_klein".into()) },
            Property { key: "profile".into(), value: Value::Str(o.levels.describe()) },
            Property { key: "text_layers_kept".into(), value: Value::Int(keep as i64) },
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
    fn text_keeps_only_the_layers_that_are_read() {
        assert_eq!(map_text("model.embed_tokens.weight", 27), Some(("text.token_embedding.weight".into(), -1)));
        assert_eq!(map_text("model.layers.26.self_attn.q_norm.weight", 27), Some(("text.layer26.attn.q_norm.weight".into(), 26)));
        assert_eq!(map_text("model.layers.3.post_attention_layernorm.weight", 27), Some(("text.layer3.ln_attn_out.weight".into(), 3)));
        assert_eq!(map_text("model.layers.27.mlp.up_proj.weight", 27), None);
        assert!(text_skipped("model.layers.27.mlp.up_proj.weight", 27) && text_skipped("model.norm.weight", 27));
        assert!(!text_skipped("model.layers.3.mlp.mystery.weight", 27) && map_text("model.layers.3.mlp.mystery.weight", 27).is_none());
    }

    #[test]
    fn dit_names_and_layers() {
        assert_eq!(map_dit("transformer_blocks.4.attn.to_out.0.weight", 5), Some(("dit.double4.img.o.weight".into(), 4)));
        assert_eq!(map_dit("transformer_blocks.0.attn.norm_added_k.weight", 5), Some(("dit.double0.txt.k_norm.weight".into(), 0)));
        assert_eq!(map_dit("transformer_blocks.1.ff_context.linear_in.weight", 5), Some(("dit.double1.txt.ff_in.weight".into(), 1)));
        assert_eq!(map_dit("single_transformer_blocks.19.attn.to_qkv_mlp_proj.weight", 5), Some(("dit.single19.qkv_mlp.weight".into(), 24)));
        assert_eq!(map_dit("norm_out.linear.weight", 5), Some(("dit.norm_out.weight".into(), -1)));
        assert_eq!(map_dit("transformer_blocks.0.attn.mystery.weight", 5), None);
        assert_eq!(expected_dit(5, 20), 169);
    }

    #[test]
    fn vae_and_levels() {
        assert_eq!(map_vae("decoder.mid_block.attentions.0.to_out.0.weight").as_deref(), Some("vae.decoder.mid_block.attentions.0.to_out.weight"));
        assert_eq!(map_vae("bn.num_batches_tracked"), None);
        let l = Levels::parse("todo=hq8,dit=hq44").unwrap();
        assert_eq!(l.of("dit.double0.img.q.weight", &[3072, 3072]).unwrap(), "hq44");
        assert_eq!(l.of("dit.mod_img.weight", &[18432, 3072]).unwrap(), "hq8");
        assert_eq!(l.of("dit.x_embedder.weight", &[3072, 128]).unwrap(), "fp16");
        assert_eq!(l.of("dit.double0.img.q_norm.weight", &[128]).unwrap(), "fp16");
        assert_eq!(l.of("text.layer0.attn.q_proj.weight", &[4096, 2560]).unwrap(), "hq8");
        assert_eq!(l.of("vae.decoder.conv_in.weight", &[512, 32, 3, 3]).unwrap(), "fp16");
        assert!(Levels::parse("experts=hq44").is_err());
    }
}
