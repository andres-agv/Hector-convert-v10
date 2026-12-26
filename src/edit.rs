//! Modificar pesos de un HNFv10 sin que nadie cargue el fichero a medias (docs/HNFV10.md §2, §7).
//!
//! `begin_edit` copia el HNF y deja la copia «en curso», con un paso que dice qué tensores se van
//! a tocar. Una herramienta externa (`hnf_refine` en Héctor) escribe esos pesos. `seal` recalcula
//! sus hashes, comprueba que los demás tensores no cambiaron y cierra el paso. Si se cortó a
//! medias, `repair` cancela el paso cuando los pesos siguen intactos.
use crate::file::{open, RangeHasher, Session};
use crate::format::State;
use crate::metadata::{step, Metadata, Property, Step, Value};
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;

/// Copia `from` en `to` y deja la copia «en curso» para que `tool` modifique los tensores cuyo
/// nombre contiene alguno de `patterns`. Cada patrón tiene que tocar algo, y se mira antes de copiar: `to` solo
/// aparece cuando ya está en curso. Devuelve cuántos tensores quedan marcados.
pub fn begin_edit<S: AsRef<str>>(from: &Path, to: &Path, tool: &str, patterns: &[S], kind: u32) -> Result<usize> {
    ensure!(!to.exists(), "{} ya existe", to.display());
    let patterns: Vec<&str> = patterns.iter().map(|p| p.as_ref()).collect();
    ensure!(!patterns.is_empty(), "falta el patrón de los tensores que se van a tocar");
    let source = open(from)?;
    for p in &patterns {
        ensure!(!p.is_empty(), "un patrón vacío marcaría todos los tensores");
        ensure!(source.metadata.tensors.iter().any(|t| t.name.contains(p)), "ningún tensor contiene «{p}»");
    }
    let part = to.with_extension("part");
    let marked = std::fs::copy(from, &part).context("copiar el HNF").and_then(|_| {
        let mut session = Session::begin(&part)?;
        let mut md = session.current().metadata.clone();
        let touched: Vec<String> = md.tensors.iter().filter(|t| patterns.iter().any(|p| t.name.contains(p)))
            .map(|t| t.name.clone()).collect();
        let count = touched.len();
        md.provenance.push(Step { kind, state: step::IN_PROGRESS, tool: tool.into(), version: String::new(), commit: String::new(),
            input: source.header.identity, output: [0; 16], calibration: String::new(), touched,
            params: vec![Property { key: "pattern".into(), value: Value::Str(patterns.join(",")) }] });
        session.commit(md, State::InProgress)?;
        Ok(count)
    }).and_then(|count| { std::fs::rename(&part, to)?; Ok(count) });
    marked.inspect_err(|_| { let _ = std::fs::remove_file(&part); })
}

/// Tokenizer, configuración, plantilla…: una edición de pesos no los toca, así que tienen que
/// seguir con su hash antes de cerrar.
fn check_resources(session: &Session, md: &Metadata, hasher: &mut RangeHasher) -> Result<()> {
    for c in md.components.iter().filter(|c| c.tensor_count == 0 && c.payload_size > 0) {
        ensure!(hasher.hash(session.file(), c.payload_offset, c.payload_size)? == c.bytes_hash,
            "el recurso {} cambió durante la edición", c.name);
    }
    Ok(())
}

/// El paso «en curso» de un fichero, o error si no lo hay.
fn pending(md: &Metadata) -> Result<usize> {
    let i = md.provenance.len().checked_sub(1).context("sin procedencia")?;
    ensure!(md.provenance[i].state == step::IN_PROGRESS, "el último paso no está en curso");
    Ok(i)
}

/// Cierra la edición: hashes nuevos de los tensores tocados, los demás comprobados contra los
/// suyos, parámetros de la herramienta (`params`) y estado completo. Devuelve los que cambiaron.
pub fn seal(path: &Path, params: Vec<Property>, calibration: &str) -> Result<usize> {
    let mut session = Session::begin_repair(path)?;
    ensure!(session.current().header.state == State::InProgress, "{} no tiene una edición en curso", path.display());
    let mut md = session.current().metadata.clone();
    let i = pending(&md)?;
    let mut hasher = RangeHasher::new();
    check_resources(&session, &md, &mut hasher)?;
    let touched: std::collections::HashSet<String> = md.provenance[i].touched.iter().cloned().collect();
    let mut changed = 0;
    for t in 0..md.tensors.len() {
        let (offset, size, name) = (md.tensors[t].offset, md.tensors[t].size, md.tensors[t].name.clone());
        let hash = hasher.hash(session.file(), offset, size)?;
        if touched.contains(&name) {
            if hash != md.tensors[t].hash { changed += 1; }
            md.tensors[t].hash = hash;
        } else {
            ensure!(hash == md.tensors[t].hash, "{name} cambió sin estar entre los tensores de la edición");
        }
    }
    for c in 0..md.components.len() { md.components[c].composite = md.composite(&md.components[c]); }
    let identity = md.identity();
    let s = &mut md.provenance[i];
    s.state = step::COMPLETE;
    s.output = identity;
    s.calibration = calibration.into();
    s.params.extend(params);
    s.params.push(Property { key: "changed_tensors".into(), value: Value::Int(changed as i64) });
    session.commit(md, State::Complete)?;
    Ok(changed)
}

/// Reparar una edición cortada: si los tensores tocados siguen con sus hashes de antes, el paso
/// se cierra como cancelado. Si cambiaron, no hay estado al que volver: hay que terminar la
/// edición (volver a lanzar la herramienta y sellar) o regenerar el fichero.
pub fn repair(path: &Path) -> Result<()> {
    let mut session = Session::begin_repair(path)?;
    ensure!(session.current().header.state == State::InProgress, "{} no necesita reparación", path.display());
    let mut md = session.current().metadata.clone();
    let i = pending(&md)?;
    let mut hasher = RangeHasher::new();
    check_resources(&session, &md, &mut hasher)?;
    for t in &md.tensors {
        if hasher.hash(session.file(), t.offset, t.size)? != t.hash {
            bail!("{} ya cambió: termina la edición (vuelve a lanzar la herramienta y sella) o regenera el fichero", t.name);
        }
    }
    md.provenance[i].state = step::CANCELLED;
    session.commit(md, State::Complete)?;
    Ok(())
}
