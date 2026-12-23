//! El muestreo que publica el fabricante, guardado como propiedades `sampling_*` de la
//! configuración (docs/HNFV10.md §26). `convert` lo toma del `generation_config.json` del
//! checkpoint; `set` lo escribe en un HNF ya convertido, en el propio fichero y sin tocar pesos.
//!
//! Lo que el fabricante no da no se escribe: el motor pone ahí lo suyo.
use crate::file::Session;
use crate::format::State;
use crate::metadata::{kind, step, Metadata, Property, Step, Value};
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;

/// Para todo el modelo; con `NO_THINKING`, para los turnos sin razonamiento.
pub const PREFIX: &str = "sampling_";
pub const NO_THINKING: &str = "sampling_no_thinking_";

/// Cada parámetro con su intervalo. `top_k` es entero y los demás, reales.
const PARAMETERS: [(&str, f64, f64); 6] = [("temperature", 0.0, 2.0), ("top_k", 1.0, 1e6), ("top_p", 0.0, 1.0),
    ("min_p", 0.0, 1.0), ("presence_penalty", -2.0, 2.0), ("repetition_penalty", 0.1, 10.0)];

pub type Values = Vec<(&'static str, Value)>;

fn parameter(name: &str, number: f64) -> Result<(&'static str, Value)> {
    let &(key, low, high) = PARAMETERS.iter().find(|p| p.0 == name).with_context(|| format!(
        "«{name}» no es un parámetro de muestreo: {}", PARAMETERS.map(|p| p.0).join(", ")))?;
    ensure!(number >= low && number <= high, "{key}={number}: va de {low} a {high}");
    // top_p 0 no deja ningún candidato.
    ensure!(key != "top_p" || number > 0.0, "top_p tiene que ser mayor que 0");
    if key != "top_k" { return Ok((key, Value::Real(number))); }
    ensure!(number.fract() == 0.0, "top_k={number}: tiene que ser entero");
    Ok((key, Value::Int(number as i64)))
}

/// `temperature=0.7,top_p=0.8,top_k=20` → sus valores, sin repetidos.
pub fn parse(spec: &str) -> Result<Values> {
    let mut out: Values = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (name, number) = part.split_once('=').with_context(|| format!("«{part}»: se escribe parámetro=valor"))?;
        let value = parameter(name.trim(), number.trim().parse().with_context(|| format!("«{part}» no es un número"))?)?;
        ensure!(out.iter().all(|(key, _)| *key != value.0), "{} está dos veces", value.0);
        out.push(value);
    }
    ensure!(!out.is_empty(), "no hay ningún parámetro en «{spec}»");
    Ok(out)
}

/// Lo que dice el `generation_config.json` de la carpeta, o nada si no hay fichero, no trae
/// muestreo o pide no muestrear (`do_sample: false`). Un `top_k` de 0 es «sin límite»: no se guarda.
pub fn from_checkpoint(model: &Path) -> Result<Values> {
    let path = model.join("generation_config.json");
    if !path.exists() { return Ok(vec![]); }
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?).with_context(|| path.display().to_string())?;
    if json["do_sample"] == false { return Ok(vec![]); }
    let mut out = Vec::new();
    for (key, ..) in PARAMETERS {
        if json[key].is_null() || (key == "top_k" && json[key] == 0) { continue; }
        let number = json[key].as_f64().with_context(|| format!("{}: {key} no es un número", path.display()))?;
        out.push(parameter(key, number).with_context(|| path.display().to_string())?);
    }
    Ok(out)
}

/// Pone los valores bajo `prefix` en el componente `config`; los que hubiera con ese prefijo se van.
fn put(md: &mut Metadata, config: u32, prefix: &str, values: &Values) {
    md.properties.retain(|(_, p)| !p.key.strip_prefix(prefix).is_some_and(|name| PARAMETERS.iter().any(|q| q.0 == name)));
    for (key, value) in values {
        md.properties.push((config, Property { key: format!("{prefix}{key}"), value: value.clone() }));
    }
}

/// Lo del checkpoint, al convertir.
pub fn push(md: &mut Metadata, config: u32, model: &Path) -> Result<()> {
    put(md, config, PREFIX, &from_checkpoint(model)?);
    Ok(())
}

/// Escribe el muestreo en un HNF ya convertido. `general` vale para todos los turnos y
/// `no_thinking`, para los que van sin razonamiento; `None` deja lo que hubiera. Solo añade
/// metadatos al final y cambia de cabecera (§2): si se corta, sigue mandando la anterior.
/// Devuelve si había algo que cambiar.
pub fn set(path: &Path, general: Option<&Values>, no_thinking: Option<&Values>, commit: &str) -> Result<bool> {
    if general.is_none() && no_thinking.is_none() { bail!("no hay muestreo que escribir"); }
    let mut session = Session::begin(path)?;
    let input = session.current().header.identity;
    let mut md = session.current().metadata.clone();
    ensure!(md.components.iter().any(|c| c.kind == kind::TOKENIZER) && !md.components.iter().any(|c| c.kind == kind::DIFFUSION),
        "{} no es un modelo de texto", path.display());
    let config = md.components.iter().find(|c| c.kind == kind::CONFIG).context("el HNF no trae configuración")?.id;
    if let Some(values) = general { put(&mut md, config, PREFIX, values); }
    if let Some(values) = no_thinking { put(&mut md, config, NO_THINKING, values); }
    let sampling = |md: &Metadata| {
        let mut found: Vec<_> = md.properties.iter().filter(|(_, p)| p.key.starts_with(PREFIX)).map(|(_, p)| p.clone()).collect();
        found.sort_by(|a, b| a.key.cmp(&b.key));
        found
    };
    let written = sampling(&md);
    if written == sampling(&session.current().metadata) { return Ok(false); }
    let output = md.identity();
    md.provenance.push(Step { kind: step::SAMPLING, state: step::COMPLETE, tool: "hnf10 sampling".into(),
        version: env!("CARGO_PKG_VERSION").into(), commit: commit.into(), input, output, calibration: String::new(),
        touched: vec![], params: written });
    session.commit(md, State::Complete)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specs_are_checked() {
        assert_eq!(parse("temperature=0.7, top_k=20,top_p=0.8").unwrap(),
            vec![("temperature", Value::Real(0.7)), ("top_k", Value::Int(20)), ("top_p", Value::Real(0.8))]);
        for bad in ["", "temperature", "temperature=x", "temperature=NaN", "temperature=3", "top_k=0", "top_k=2.5", "top_p=0",
                    "top_p=1.2", "calor=1", "top_k=20,top_k=30"] {
            assert!(parse(bad).is_err(), "«{bad}» debería rechazarse");
        }
    }

    #[test]
    fn checkpoint_values_and_what_it_leaves_out() {
        let dir = std::env::temp_dir().join(format!("hnf10-muestreo-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(from_checkpoint(&dir).unwrap().is_empty());
        let with = |text: &str| { std::fs::write(dir.join("generation_config.json"), text).unwrap(); from_checkpoint(&dir) };
        assert_eq!(with(r#"{"do_sample":true,"temperature":1.0,"top_k":20,"top_p":0.95,"eos_token_id":[1,2]}"#).unwrap(),
            vec![("temperature", Value::Real(1.0)), ("top_k", Value::Int(20)), ("top_p", Value::Real(0.95))]);
        // Lo que falta no se inventa, y sin límite de candidatos no es un top_k.
        assert_eq!(with(r#"{"temperature":1,"top_k":0,"top_p":null}"#).unwrap(), vec![("temperature", Value::Real(1.0))]);
        assert!(with(r#"{"do_sample":false,"temperature":1.0}"#).unwrap().is_empty());
        assert!(with(r#"{"temperature":"alta"}"#).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
