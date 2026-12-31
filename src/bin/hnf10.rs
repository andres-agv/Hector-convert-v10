//! hnf10: herramientas del contenedor HNFv10.
use anyhow::Result;
use clap::{Parser, Subcommand};
use helios_convert_v10::{edit, file::{open, verify_tensors}, fixtures, metadata::{step, Value}, migrate::migrate};
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Herramientas de HNFv10")]
struct Cli { #[command(subcommand)] command: Command }

#[derive(Subcommand)]
enum Command {
    /// Pasa un HNFv9 a HNFv10 sin tocar los pesos y lo verifica byte a byte.
    Migrate {
        #[arg(long)] from: PathBuf,
        #[arg(long)] to: PathBuf,
        /// chat_template.jinja del checkpoint, guardado tal cual como componente opcional.
        #[arg(long)] template: Option<PathBuf>,
        /// Commit de helios_convert_v10 con el que se migra, para la procedencia.
        #[arg(long, default_value = "")] commit: String,
    },
    /// Añade la torre visual del checkpoint a un HNFv10 de texto sin tocar sus pesos.
    AddVision {
        #[arg(long)] from: PathBuf,
        /// Carpeta del checkpoint original (config.json, processor_config.json, safetensors).
        #[arg(long)] model: PathBuf,
        #[arg(long)] to: PathBuf,
        #[arg(long, default_value = "")] commit: String,
    },
    /// Componentes, tensores y procedencia.
    Info { file: PathBuf },
    /// Verificación profunda: el hash de cada tensor y de cada payload.
    Verify { file: PathBuf },
    /// Convierte un checkpoint de safetensors a HNFv10, según su config.json: Gemma 4 (el MoE
    /// 26B o uno denso, E2B y E4B), la familia Qwen3.5 (densos y MoE, también el 3.6) o el Qwen4 MoE.
    Convert {
        #[arg(long)] model: PathBuf,
        #[arg(long)] out: PathBuf,
        /// Denso: añade la torre visual en el mismo fichero, como componente opcional.
        #[arg(long)] vision: bool,
        /// Denso: MLP y tabla PLE en HQ44 (unos 5 GB el E4B); si no, todo en HQ8 («q8»).
        #[arg(long)] compacto: bool,
        /// Denso: formato de la tabla PLE aparte del perfil: hq44, hq52 o hq8.
        #[arg(long)] ple: Option<String>,
        /// Denso: escalón del embedding, hq8 (por defecto), hq52 o hq44.
        #[arg(long)] embedding: Option<String>,
        /// Denso: escalón de la atención, hq8 (por defecto), hq52, hq44 o fp16 (para medir).
        #[arg(long)] attention: Option<String>,
        /// Denso: escalón solo de attn.v_proj (hq8, hq52 o hq44); pisa a --attention para esa matriz.
        #[arg(long)] attention_v: Option<String>,
        /// Denso: escalón de la MLP entera; por defecto, el del perfil (HQ44 en el compacto).
        #[arg(long)] mlp: Option<String>,
        /// Denso: escalón solo del mlp.down; pisa a --mlp para esa matriz.
        #[arg(long)] mlp_down: Option<String>,
        /// Denso: copia el perfil, la PLE, los escalones y la calibración de otro HNFv10.
        /// Lo que se pase a mano manda sobre lo que diga ese fichero.
        #[arg(long)] like: Option<PathBuf>,
        /// Atención, MLP compartida y embedding en HQ8 (perfil compacto); si no, HQ44.
        #[arg(long)] dense_hq8: bool,
        /// MoE (Gemma 4 y Qwen): capas con el `down` de los expertos en HQ52, como `0,1,2,26-29`
        /// (el resto, HQ44). En Qwen pide `experts=hq44` en --escalones.
        #[arg(long)] experts_down_hq52: Option<String>,
        /// Importancia HQ44: por experto en el MoE (layerN.gate_up.f32 y layerN.down.f32), y por
        /// columna de cada mlp.down en el denso (text.layerN.mlp.down.weight.f32). En Qwen, un
        /// `<nombre del peso en el checkpoint>.f32` por matriz; en los expertos, [expertos, columnas].
        #[arg(long)] importance: Option<PathBuf>,
        /// Qwen3.5 y Qwen4: escalón por grupo de matrices, `grupo=escalón` separados por comas.
        /// Grupos emb, head, attn, lin, mlp, mlp_down, experts y todo; escalones fp16, hq8, hq52,
        /// hq44 y hq31_g16.
        /// En el Qwen4, `ple` es la tabla de n-gramas (fp16, q8 o iq4nl) y `mixers` los mezcladores (fp16 o hq8). Sin esto, todo en
        /// FP16. Ejemplo: `todo=hq8,experts=hq44,ple=iq4nl`. En FLUX.2 los grupos son text
        /// (codificador), dit (bloques del DiT), io (el resto del DiT) y todo.
        #[arg(long)] escalones: Option<String>,
        /// Qwen-Image-2512: la LoRA Lightning que se fusiona; con ella la modulación va en tablas
        /// para sus pasos fijos (docs/HNFV10.md §22). Wan 2.2: la carpeta con sus dos LoRA de 4 pasos
        /// (por defecto, `lora-4pasos/` del checkpoint; §27).
        #[arg(long)] lora: Option<PathBuf>,
        /// Qwen-Image-2512: los pasos para los que está destilada la LoRA (8 o 4).
        #[arg(long, default_value_t = 8)] pasos: usize,
        /// Qwen-Image-2512 y Wan 2.2, para pruebas: solo los primeros N bloques de cada DiT.
        #[arg(long)] bloques: Option<usize>,
        /// Muse Glimmer: la carpeta del borrador DFlash-2 (el repositorio `-assistant`); por defecto,
        /// `assistant/` del checkpoint (docs/HNFV10.md §29).
        #[arg(long)] borrador: Option<PathBuf>,
        #[arg(long, default_value = "")] commit: String,
        #[arg(long, default_value_t = 10)] threads: usize,
    },
    /// Copia un HNFv10 pasando a HQ8 matrices que lleva en FP16; lo ya cuantizado no cambia.
    /// No necesita el checkpoint y conserva los pesos refinados.
    Requantize {
        #[arg(long)] from: PathBuf,
        #[arg(long)] to: PathBuf,
        /// Qué grupos pasan a HQ8, como en `convert`. Ejemplo: `mixers=hq8` (los mezcladores del Qwen4).
        #[arg(long)] escalones: String,
        #[arg(long, default_value = "")] commit: String,
    },
    /// Escribe en un HNFv10 ya convertido el muestreo que recomienda el fabricante, en el propio
    /// fichero y sin tocar los pesos. `convert` ya guarda el del checkpoint.
    Sampling {
        file: PathBuf,
        /// Carpeta con el generation_config.json del fabricante.
        #[arg(long)] model: Option<PathBuf>,
        /// Valores a mano, `temperature=1.0,top_p=0.95,top_k=20`: completan o pisan los de --model.
        /// También min_p, presence_penalty y repetition_penalty.
        #[arg(long)] general: Option<String>,
        /// Los de los turnos sin razonamiento, si la ficha del modelo pide otros.
        #[arg(long)] no_thinking: Option<String>,
        #[arg(long, default_value = "")] commit: String,
    },
    /// Guarda en un HNF de texto ya convertido una LoRA que solo toque la cabeza (docs/HNFV10.md §28), en el
    /// propio fichero y sin tocar los pesos. Si ya llevaba una, la sustituye.
    AddLora {
        file: PathBuf,
        /// Carpeta del adaptador PEFT: adapter_config.json y adapter_model.safetensors.
        lora: PathBuf,
        /// Con qué nombre se guarda; es el que dice el motor al cargar. Por defecto, el de la carpeta.
        #[arg(long)] name: Option<String>,
        /// De dónde sale y su licencia, para la procedencia.
        #[arg(long, default_value = "")] source: String,
        #[arg(long, default_value = "")] commit: String,
    },
    /// Quita la LoRA que se guardó con add-lora.
    RemoveLora {
        file: PathBuf,
        #[arg(long, default_value = "")] commit: String,
    },
    /// Copia un HNFv10 y deja la copia «en curso» para que una herramienta modifique pesos.
    BeginEdit {
        #[arg(long)] from: PathBuf,
        #[arg(long)] to: PathBuf,
        /// Herramienta que hará la edición, para la procedencia.
        #[arg(long, default_value = "hnf_refine")] tool: String,
        /// Se tocan los tensores cuyo nombre contiene alguno de estos textos: separados por comas o
        /// repitiendo la opción. Cada uno tiene que tocar algo. Para `qwen35_refine`, `.m`, y con su `--attn 1`,
        /// `.m,.attn.,.lin.` (sin `.lin.` si el modelo no tiene capas lineales).
        #[arg(long, value_delimiter = ',', default_value = ".moe.experts.")] touch: Vec<String>,
    },
    /// Cierra una edición: hashes nuevos, comprobación del resto y parámetros del registro.
    Seal {
        file: PathBuf,
        /// record.json de la herramienta (hnf_refine lo deja en su carpeta de trabajo).
        #[arg(long)] record: Option<PathBuf>,
    },
    /// Compara dos HNFv10 tensor a tensor: iguales, misma rejilla HQ44 con otros códigos, o distintos.
    Compare { a: PathBuf, b: PathBuf },
    /// Cancela una edición cortada si los pesos siguen intactos.
    Repair { file: PathBuf },
    /// HNFv10 de prueba para el lector del motor (Hector-engine/tests/data/hnf10).
    #[command(hide = true)]
    Fixtures { dir: PathBuf },
}

fn rayon_threads(n: usize) -> Result<()> {
    rayon::ThreadPoolBuilder::new().num_threads(n).build_global()?;
    Ok(())
}

/// `0,1,2,26-29` → [0, 1, 2, 26, 27, 28, 29].
fn parse_layers(spec: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => { let (a, b): (usize, usize) = (a.parse()?, b.parse()?); anyhow::ensure!(a <= b, "rango {part} al revés"); out.extend(a..=b); }
            None => out.push(part.parse()?),
        }
    }
    out.sort_unstable(); out.dedup();
    Ok(out)
}

fn hex(h: &[u8; 16]) -> String { h.iter().map(|b| format!("{b:02x}")).collect() }

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Migrate { from, to, template, commit } => {
            let report = migrate(&from, &to, template.as_deref(), &commit)?;
            for note in &report.notes { println!("{note}"); }
            println!("listo: {} ({} tensores, {} bytes de texto), identidad {}", to.display(), report.tensors, report.text_bytes, hex(&report.identity));
        }
        Command::AddVision { from, model, to, commit } => {
            let r = helios_convert_v10::vision::add_vision(&from, &model, &to, &commit)?;
            println!("listo: {} ({} tensores de visión, {} bytes; {} valores no exactos en FP16; memoria de trabajo {} bytes con el máximo de parches), identidad {}",
                to.display(), r.tensors, r.weight_bytes, r.inexact, r.scratch_bytes_at_max, hex(&r.identity));
        }
        Command::Info { file } => {
            let o = open(&file)?;
            println!("HNFv10, cabecera {} secuencia {}, identidad {}", if o.slot == 0 { "A" } else { "B" }, o.header.sequence, hex(&o.header.identity));
            for c in &o.metadata.components {
                println!("  componente {} «{}» tipo {} {}: {} bytes en {}, {} tensores",
                    c.id, c.name, c.kind, if c.required { "obligatorio" } else { "opcional" }, c.payload_size, c.payload_offset, c.tensor_count);
            }
            for (c, p) in &o.metadata.properties {
                let v = match &p.value { Value::Real(x) => x.to_string(), Value::Int(x) => x.to_string(), Value::Bool(x) => x.to_string(),
                    Value::Str(x) => x.clone(), Value::Bytes(x) => format!("{} bytes", x.len()) };
                println!("  propiedad de {c}: {} = {v}", p.key);
            }
            for s in &o.metadata.provenance {
                println!("  paso {} «{}» {} {} params, {} tensores tocados", s.kind, s.tool, s.version, s.params.len(), s.touched.len());
                // La receta: sin esto el fichero sabe como se hizo pero no lo cuenta.
                for q in &s.params {
                    let v = match &q.value { Value::Real(x) => x.to_string(), Value::Int(x) => x.to_string(),
                        Value::Bool(x) => x.to_string(), Value::Str(x) => x.clone(), Value::Bytes(x) => format!("{} bytes", x.len()) };
                    println!("      {} = {v}", q.key);
                }
            }
        }
        Command::Convert { model, out, vision, compacto, ple, embedding, attention, attention_v, mlp, mlp_down, like, dense_hq8, experts_down_hq52, importance, escalones, lora, pasos, bloques, borrador, commit, threads } => {
            rayon_threads(threads)?;
            if helios_convert_v10::qimage2512::is_qimage2512(&model) {
                // Qwen-Image-2512 con su LoRA Lightning: escalones por --escalones (text, dit, io).
                anyhow::ensure!(!vision && !compacto && !dense_hq8 && experts_down_hq52.is_none() && ple.is_none() && embedding.is_none() && attention.is_none() && attention_v.is_none()
                    && mlp.is_none() && mlp_down.is_none() && like.is_none() && importance.is_none(),
                    "Qwen-Image-2512 elige formato con --escalones (text, dit, io o todo) y la LoRA con --lora");
                let lora = anyhow::Context::context(lora.as_deref(), "Qwen-Image-2512 necesita --lora (la LoRA Lightning): la modulación se precalcula para sus pasos")?;
                let levels = match &escalones {
                    Some(spec) => helios_convert_v10::qimage2512::Levels::parse(spec)?,
                    None => helios_convert_v10::qimage2512::Levels::fp16(),
                };
                let identity = helios_convert_v10::qimage2512::convert(&helios_convert_v10::qimage2512::Options {
                    model: &model, out: &out, commit: &commit, levels, lora, steps: pasos, max_blocks: bloques })?;
                println!("{} convertido: identidad {}", out.display(), identity.iter().map(|b| format!("{b:02x}")).collect::<String>());
                return Ok(());
            }
            if helios_convert_v10::wan22::is_wan22(&model) {
                // Wan 2.2 A14B (T2V o I2V) con sus dos LoRA de 4 pasos: escalones por --escalones (text, high, low, dit, io).
                anyhow::ensure!(!vision && !compacto && !dense_hq8 && experts_down_hq52.is_none() && ple.is_none() && embedding.is_none() && attention.is_none() && attention_v.is_none()
                    && mlp.is_none() && mlp_down.is_none() && like.is_none(),
                    "Wan 2.2 elige formato con --escalones (text, high, low, dit, io o todo) y las LoRA con --lora <carpeta>");
                let lora = lora.unwrap_or_else(|| model.join("lora-4pasos"));
                let levels = match &escalones {
                    Some(spec) => helios_convert_v10::wan22::Levels::parse(spec)?,
                    None => helios_convert_v10::wan22::Levels::fp16(),
                };
                let identity = helios_convert_v10::wan22::convert(&helios_convert_v10::wan22::Options {
                    model: &model, out: &out, commit: &commit, levels, lora: &lora, importance: importance.as_deref(), max_blocks: bloques })?;
                println!("{} convertido: identidad {}", out.display(), identity.iter().map(|b| format!("{b:02x}")).collect::<String>());
                return Ok(());
            }
            anyhow::ensure!(lora.is_none() && bloques.is_none(), "--lora y --bloques son de Qwen-Image-2512 y Wan 2.2");
            if helios_convert_v10::inkling2::is_inkling2(&model) {
                // Inkling 2 Mini, con sus nombres originales: escalones por --escalones (emb, head, attn, experts).
                anyhow::ensure!(!vision && !compacto && !dense_hq8 && experts_down_hq52.is_none() && ple.is_none() && embedding.is_none()
                    && attention.is_none() && attention_v.is_none() && mlp.is_none() && mlp_down.is_none() && like.is_none()
                    && importance.is_none(),
                    "Inkling 2 elige formato con --escalones (emb, head, attn, experts o todo); la visión aún no se convierte");
                let levels = match &escalones {
                    Some(spec) => helios_convert_v10::inkling2::Levels::parse(spec)?,
                    None => helios_convert_v10::inkling2::Levels::fp16(),
                };
                let identity = helios_convert_v10::inkling2::convert(&helios_convert_v10::inkling2::Options {
                    model: &model, out: &out, commit: &commit, levels })?;
                println!("{} convertido: identidad {}", out.display(), identity.iter().map(|b| format!("{b:02x}")).collect::<String>());
                return Ok(());
            }
            if helios_convert_v10::glimmer::is_glimmer(&model) {
                // Muse Glimmer 1.5 INT4: los pesos van como los publica Meta, con la visión y el borrador.
                anyhow::ensure!(!vision && !compacto && !dense_hq8 && experts_down_hq52.is_none() && ple.is_none() && embedding.is_none()
                    && attention.is_none() && attention_v.is_none() && mlp.is_none() && mlp_down.is_none() && like.is_none()
                    && importance.is_none() && escalones.is_none(),
                    "Muse Glimmer no lleva opciones de formato: sus pesos INT4 se copian tal cual, con la visión");
                let own = model.join("assistant");
                let draft = borrador.or_else(|| own.join("config.json").exists().then_some(own));
                if draft.is_none() { eprintln!("aviso: sin borrador (ni --borrador ni {}/assistant): el HNF va sin acelerador", model.display()); }
                let identity = helios_convert_v10::glimmer::convert(&helios_convert_v10::glimmer::Options {
                    model: &model, out: &out, commit: &commit, draft: draft.as_deref() })?;
                println!("{} convertido: identidad {}", out.display(), hex(&identity));
                return Ok(());
            }
            anyhow::ensure!(borrador.is_none(), "--borrador es de Muse Glimmer");
            if helios_convert_v10::qimage21::is_qimage21(&model) {
                // Qwen-Image-2.1 (hex-image), en formato diffusers: sus escalones van por --escalones (text, dit, io).
                anyhow::ensure!(!vision && !compacto && !dense_hq8 && experts_down_hq52.is_none() && ple.is_none() && embedding.is_none() && attention.is_none() && attention_v.is_none()
                    && mlp.is_none() && mlp_down.is_none() && like.is_none() && importance.is_none(),
                    "Qwen-Image-2.1 elige formato con --escalones (text, dit, io o todo) y lleva la visión siempre");
                let levels = match &escalones {
                    Some(spec) => helios_convert_v10::qimage21::Levels::parse(spec)?,
                    None => helios_convert_v10::qimage21::Levels::fp16(),
                };
                let identity = helios_convert_v10::qimage21::convert(&helios_convert_v10::qimage21::Options {
                    model: &model, out: &out, commit: &commit, levels })?;
                println!("{} convertido: identidad {}", out.display(), identity.iter().map(|b| format!("{b:02x}")).collect::<String>());
                return Ok(());
            }
            if helios_convert_v10::flux2::is_flux2(&model) {
                // FLUX.2 [klein], en formato diffusers: sus escalones van por --escalones (text, dit, io).
                anyhow::ensure!(!vision && !compacto && !dense_hq8 && experts_down_hq52.is_none() && ple.is_none() && embedding.is_none() && attention.is_none() && attention_v.is_none()
                    && mlp.is_none() && mlp_down.is_none() && like.is_none() && importance.is_none(),
                    "FLUX.2 elige formato con --escalones (text, dit, io o todo): las demás opciones no aplican");
                let levels = match &escalones {
                    Some(spec) => helios_convert_v10::flux2::Levels::parse(spec)?,
                    None => helios_convert_v10::flux2::Levels::fp16(),
                };
                let identity = helios_convert_v10::flux2::convert(&helios_convert_v10::flux2::Options {
                    model: &model, out: &out, commit: &commit, levels })?;
                println!("{} convertido: identidad {}", out.display(), identity.iter().map(|b| format!("{b:02x}")).collect::<String>());
                return Ok(());
            }
            if helios_convert_v10::minicpm5::is_minicpm5(&model) {
                // MiniCPM5 MoE: escalones por --escalones (emb, head, attn, mlp, mlp_down, experts), como Qwen3.5.
                anyhow::ensure!(!vision && !compacto && !dense_hq8 && ple.is_none() && embedding.is_none() && attention.is_none()
                    && attention_v.is_none() && mlp.is_none() && mlp_down.is_none() && like.is_none(),
                    "MiniCPM5 elige formato con --escalones y no tiene visión");
                let down_hq52 = parse_layers(experts_down_hq52.as_deref().unwrap_or(""))?;
                let levels = match &escalones {
                    Some(spec) => helios_convert_v10::qwen35::Levels::parse(spec)?,
                    None => helios_convert_v10::qwen35::Levels::fp16(),
                };
                let identity = helios_convert_v10::minicpm5::convert(&helios_convert_v10::minicpm5::Options {
                    model: &model, out: &out, commit: &commit, levels, importance: importance.as_deref(),
                    experts_down_hq52: &down_hq52 })?;
                println!("{} convertido: identidad {}", out.display(), identity.iter().map(|b| format!("{b:02x}")).collect::<String>());
                return Ok(());
            }
            let config: serde_json::Value = serde_json::from_slice(&std::fs::read(model.join("config.json"))?)?;
            if config["model_type"] == "qwen3_5" || config["model_type"] == "qwen3_5_moe" || config["model_type"] == "qwen4_moe" {
                // La familia Qwen3.5: sus escalones van por --escalones, no por las opciones de Gemma.
                anyhow::ensure!(!compacto && !dense_hq8 && ple.is_none() && embedding.is_none() && attention.is_none() && attention_v.is_none()
                    && mlp.is_none() && mlp_down.is_none() && like.is_none(),
                    "Qwen3.5 elige formato con --escalones: las opciones de Gemma no aplican");
                let down_hq52 = parse_layers(experts_down_hq52.as_deref().unwrap_or(""))?;
                let levels = match &escalones {
                    Some(spec) => helios_convert_v10::qwen35::Levels::parse(spec)?,
                    None => helios_convert_v10::qwen35::Levels::fp16(),
                };
                let identity = helios_convert_v10::qwen35::convert(&helios_convert_v10::qwen35::Options {
                    model: &model, out: &out, commit: &commit, levels, vision, importance: importance.as_deref(),
                    experts_down_hq52: &down_hq52 })?;
                println!("{} convertido: identidad {}", out.display(), identity.iter().map(|b| format!("{b:02x}")).collect::<String>());
                return Ok(());
            }
            anyhow::ensure!(escalones.is_none(), "--escalones es de la familia Qwen3.5");
            if config["text_config"]["enable_moe_block"] != true {
                anyhow::ensure!(!dense_hq8, "--dense-hq8 es del MoE; el denso ya va en HQ8");
                anyhow::ensure!(experts_down_hq52.is_none(), "--experts-down-hq52 es del MoE");
                // La receta de otro fichero, si se pide. Los flags explicitos pisan lo que diga.
                let (mut compacto, mut ple, mut embedding, mut attention, mut importance) =
                    (compacto, ple, embedding, attention, importance);
                let mut attention_v = attention_v;
                let (mut mlp, mut mlp_down) = (mlp, mlp_down);
                if let Some(path) = &like {
                    let recipe = helios_convert_v10::file::open(path)?;
                    let step = recipe.metadata.provenance.first()
                        .ok_or_else(|| anyhow::anyhow!("{} no tiene procedencia", path.display()))?;
                    let value_of = |clave: &str| step.params.iter().find(|q| q.key == clave)
                        .and_then(|q| if let helios_convert_v10::metadata::Value::Str(x) = &q.value { Some(x.clone()) } else { None })
                        .map(|x| helios_convert_v10::metadata::canonical_dtype(&x));
                    match value_of("profile").as_deref() {
                        Some("compacto") => compacto = true,
                        Some("q8") => compacto = false,
                        otro => anyhow::bail!("{}: perfil «{}» que no se sabe rehacer", path.display(), otro.unwrap_or("ausente")),
                    }
                    // Los valores pasan por canonical_dtype: los HNF de antes del 2026-12-06 dicen hq8k, hq52k.
                    if ple.is_none() { ple = value_of("ple").filter(|x| x == "hq52" || x == "hq8"); }
                    if embedding.is_none() { embedding = value_of("embedding"); }
                    // «atencion» es la clave que escribieron los HNF de la primera tanda.
                    if attention.is_none() { attention = value_of("attention").or_else(|| value_of("atencion")); }
                    if attention_v.is_none() { attention_v = value_of("attention_v"); }
                    let propio = |x: &String| x != "from profile" && x != "del perfil";
                    if mlp.is_none() { mlp = value_of("mlp").filter(propio); }
                    if mlp_down.is_none() { mlp_down = value_of("mlp_down").filter(propio); }
                    if importance.is_none() {
                        if let Some(cal) = value_of("calibration").filter(|c| c != "none") {
                            let dir = PathBuf::from(&cal);
                            anyhow::ensure!(dir.is_dir(), "{} se calibró con «{cal}», que no es un directorio aquí: pásalo con --importance", path.display());
                            importance = Some(dir);
                        }
                    }
                    eprintln!("receta de {}: perfil {}, ple {:?}, embedding {:?}, atencion {:?}, importancia {:?}",
                              path.display(), if compacto { "compacto" } else { "q8" }, ple, embedding, attention, importance);
                }
                // Las opciones de la línea de órdenes admiten también los nombres con K de antes.
                let canon = |v: &Option<String>| v.as_deref().map(helios_convert_v10::metadata::canonical_dtype);
                let ple_table = match canon(&ple).as_deref() {
                    None | Some("hq44") => helios_convert_v10::gemma4_dense::Ple::FromProfile,
                    Some("hq52") => helios_convert_v10::gemma4_dense::Ple::Hq52,
                    Some("hq8") => helios_convert_v10::gemma4_dense::Ple::Hq8,
                    Some(otro) => anyhow::bail!("--ple {otro}: solo hq44, hq52 o hq8"),
                };
                let level = |v: &Option<String>| match canon(v).as_deref() {
                    None | Some("hq8") => Ok(helios_convert_v10::gemma4_dense::Level::Hq8),
                    Some("hq52") => Ok(helios_convert_v10::gemma4_dense::Level::Hq52),
                    Some(otro) => Err(anyhow::anyhow!("{otro}: solo hq8 o hq52")),
                };
                // La atención y el embedding admiten además HQ44, como en el 26B, y FP16 para medir.
                let attention_level = |v: &Option<String>| match canon(v).as_deref() {
                    Some("hq44") => Ok(helios_convert_v10::gemma4_dense::Level::Hq44),
                    Some("fp16") => Ok(helios_convert_v10::gemma4_dense::Level::Fp16),
                    _ => level(v),
                };
                let mlp_level = |v: &Option<String>| match canon(v).as_deref() {
                    None => Ok(helios_convert_v10::gemma4_dense::Mlp::FromProfile),
                    Some("hq44") => Ok(helios_convert_v10::gemma4_dense::Mlp::FromProfile),
                    Some("hq52") => Ok(helios_convert_v10::gemma4_dense::Mlp::Hq52),
                    Some("hq8") => Ok(helios_convert_v10::gemma4_dense::Mlp::Hq8),
                    Some(otro) => Err(anyhow::anyhow!("{otro}: solo hq44, hq52 o hq8")),
                };
                let chosen_mlp = mlp_level(&mlp)?;
                let identity = helios_convert_v10::gemma4_dense::convert(&helios_convert_v10::gemma4_dense::Options {
                    mlp: chosen_mlp,
                    mlp_down: if mlp_down.is_some() { mlp_level(&mlp_down)? } else { chosen_mlp },
                    model: &model, out: &out, vision, commit: &commit, ple: ple_table,
                    embedding: attention_level(&embedding)?, attention: attention_level(&attention)?,
                    attention_v: if attention_v.is_some() { Some(attention_level(&attention_v)?) } else { None },
                    importance: importance.as_deref(),
                    profile: if compacto { helios_convert_v10::gemma4_dense::Profile::Compacto } else { helios_convert_v10::gemma4_dense::Profile::Q8 } })?;
                println!("listo: {}, identidad {}", out.display(), hex(&identity));
                return Ok(());
            }
            anyhow::ensure!(!vision && !compacto && ple.is_none() && embedding.is_none() && attention.is_none() && attention_v.is_none()
                && mlp.is_none() && mlp_down.is_none() && like.is_none(),
                "en el MoE la visión se añade con add-vision y el perfil va con --dense-hq8");
            let dense = if dense_hq8 { helios_convert_v10::moe_experimental::DenseFormat::Hq8 } else { helios_convert_v10::moe_experimental::DenseFormat::Hq44 };
            let down_hq52 = parse_layers(experts_down_hq52.as_deref().unwrap_or(""))?;
            let identity = helios_convert_v10::convert::convert(&helios_convert_v10::convert::Options {
                model: &model, out: &out, dense, importance: importance.as_deref(), commit: &commit, batch_rows: 128, down_hq52 })?;
            println!("listo: {}, identidad {}", out.display(), hex(&identity));
        }
        Command::Requantize { from, to, escalones, commit } => {
            let r = helios_convert_v10::requantize::requantize(&from, &to, &escalones, &commit)?;
            println!("listo: {} ({} tensores a HQ8, {} bytes menos), identidad {}", to.display(), r.changed, r.saved, hex(&r.identity));
        }
        Command::Sampling { file, model, general, no_thinking, commit } => {
            use helios_convert_v10::sampling;
            let mut values = match &model {
                Some(dir) => sampling::from_checkpoint(dir)?,
                None => vec![],
            };
            anyhow::ensure!(model.is_none() || !values.is_empty() || general.is_some(), "el generation_config.json no está o no trae muestreo");
            for value in general.as_deref().map(sampling::parse).transpose()?.unwrap_or_default() {
                values.retain(|(key, _)| *key != value.0);
                values.push(value);
            }
            let plain = no_thinking.as_deref().map(sampling::parse).transpose()?;
            let changed = sampling::set(&file, (!values.is_empty()).then_some(&values), plain.as_ref(), &commit)?;
            println!("{}: {}", file.display(), if changed { "muestreo escrito" } else { "ya lo llevaba, no cambia nada" });
        }
        Command::AddLora { file, lora, name, source, commit } => {
            let l = helios_convert_v10::lora::read_peft(&lora)?;
            let name = match name {
                Some(name) => name,
                None => lora.canonicalize()?.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            };
            helios_convert_v10::lora::add(&file, &l, &name, &source, &commit)?;
            println!("{}: LoRA «{name}» guardada, rango {}, escala {}", file.display(), l.rank, l.scale);
        }
        Command::RemoveLora { file, commit } => {
            helios_convert_v10::lora::remove(&file, &commit)?;
            println!("{}: sin LoRA", file.display());
        }
        Command::BeginEdit { from, to, tool, touch } => {
            let n = edit::begin_edit(&from, &to, &tool, &touch, step::REFINE)?;
            println!("{}: {n} tensores en edición por {tool}", to.display());
        }
        Command::Seal { file, record } => {
            let (mut params, mut calibration) = (Vec::new(), String::new());
            if let Some(path) = record {
                let json: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
                anyhow::ensure!(json["complete"] == true, "el registro dice que la herramienta no terminó");
                helios_convert_v10::migrate::flat_params(&json, &mut params);
                calibration = json["calibration"]["ids_fnv1a64"].as_str().unwrap_or("").to_string();
            }
            let changed = edit::seal(&file, params, &calibration)?;
            println!("sellado: {changed} tensores cambiaron");
        }
        Command::Compare { a, b } => {
            use helios_convert_v10::pio::FileExt;
            let (oa, ob) = (open(&a)?, open(&b)?);
            // Los hashes guardados solo valen si los bytes los cumplen.
            for (path, opened) in [(&a, &oa), (&b, &ob)] {
                let bad = verify_tensors(path, &opened.metadata)?;
                anyhow::ensure!(bad.is_empty(), "{}: bytes que no cumplen su hash: {bad:?}", path.display());
            }
            use helios_convert_v10::metadata::canonical_dtype;
            let (fa, fb) = (std::fs::File::open(&a)?, std::fs::File::open(&b)?);
            let index: std::collections::HashMap<&str, &helios_convert_v10::metadata::Tensor> =
                ob.metadata.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
            let (mut same, mut grid, mut other) = (0, 0, Vec::new());
            for t in &oa.metadata.tensors {
                let Some(u) = index.get(t.name.as_str()) else { other.push(format!("{} falta en B", t.name)); continue };
                let kind_of = |o: &helios_convert_v10::file::Opened, id: u32| o.metadata.components.iter().find(|c| c.id == id).map(|c| c.kind);
                if canonical_dtype(&t.dtype) != canonical_dtype(&u.dtype) || t.shape != u.shape || t.logical_last != u.logical_last || t.experts != u.experts
                    || t.layer != u.layer || t.size != u.size || kind_of(&oa, t.component) != kind_of(&ob, u.component) {
                    other.push(format!("{}: descriptores distintos", t.name));
                    continue;
                }
                if t.hash == u.hash { same += 1; continue; }
                if canonical_dtype(&t.dtype) == "hq44" {
                    let (mut x, mut y) = (vec![0u8; t.size as usize], vec![0u8; u.size as usize]);
                    fa.read_exact_at(&mut x, t.offset)?; fb.read_exact_at(&mut y, u.offset)?;
                    if x.chunks_exact(152).zip(y.chunks_exact(152)).all(|(p, q)| p[..24] == q[..24]) { grid += 1; continue; }
                }
                other.push(t.name.clone());
            }
            let names_a: std::collections::HashSet<&str> = oa.metadata.tensors.iter().map(|t| t.name.as_str()).collect();
            for u in &ob.metadata.tensors { if !names_a.contains(u.name.as_str()) { other.push(format!("{} sobra en B", u.name)); } }
            println!("{same} tensores iguales, {grid} HQ44 con la misma rejilla y otros códigos, {} distintos", other.len());
            for name in other.iter().take(20) { println!("  distinto: {name}"); }
            for c in oa.metadata.components.iter().filter(|c| c.tensor_count == 0) {
                let twin = ob.metadata.components.iter().find(|d| d.kind == c.kind);
                println!("  componente {}: {}", c.name, match twin { Some(d) if d.bytes_hash == c.bytes_hash => "igual", Some(_) => "DISTINTO", None => "falta en B" });
            }
            for d in ob.metadata.components.iter().filter(|d| !oa.metadata.components.iter().any(|c| c.kind == d.kind)) {
                println!("  componente {}: sobra en B", d.name);
            }
        }
        Command::Repair { file } => {
            edit::repair(&file)?;
            println!("reparado: la edición se cerró como cancelada");
        }
        Command::Fixtures { dir } => {
            fixtures::write(&dir)?;
            println!("fixtures en {}", dir.display());
        }
        Command::Verify { file } => {
            let o = open(&file)?;
            let bad = verify_tensors(&file, &o.metadata)?;
            if bad.is_empty() { println!("verificado: {} tensores y payloads correctos", o.metadata.tensors.len()); }
            else { anyhow::bail!("no cuadran: {bad:?}"); }
        }
    }
    Ok(())
}
