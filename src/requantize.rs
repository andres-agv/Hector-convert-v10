//! Pasar a HQ8 matrices que un HNFv10 lleva en FP16, sin volver al checkpoint.
//!
//! Copia el fichero entero, comprobando el hash de cada tensor al leerlo, y solo cambia las
//! matrices en FP16 a las que `--escalones` da HQ8. Las que ya van cuantizadas salen byte a byte
//! iguales: un modelo refinado (GPTQ) conserva su refinado. Es la misma cuenta que hace `convert`
//! cuando el checkpoint se guarda en FP16 sin pérdida.
use crate::file::{open, Builder};
use crate::format::align_up;
use crate::metadata::{canonical_dtype, step, Metadata, Property, Step, Tensor, Value};
use crate::pio::FileExt;
use crate::qwen35::{Hashing, Levels, TENSOR_ALIGN};
use anyhow::{ensure, Context, Result};
use half::f16;
use std::fs::File;
use std::io::Write;
use std::path::Path;

const COPY_BYTES: u64 = 16 << 20;

pub struct Report {
    pub changed: usize,
    pub saved: u64,
    pub identity: [u8; 16],
}

/// Si `levels` manda este tensor a HQ8. Solo mira los de texto que siguen en FP16.
fn wanted(t: &Tensor, levels: &Levels) -> Result<bool> {
    let Some(name) = t.name.strip_prefix("text.") else { return Ok(false) };
    if canonical_dtype(&t.dtype) != "fp16" { return Ok(false); }
    let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
    let level = levels.of(name, &shape)?;
    ensure!(level == "fp16" || level == "hq8", "{}: requantize solo pasa a hq8, no a {level}", t.name);
    Ok(level == "hq8")
}

/// Copia los bytes de un tensor (o de un recurso) y comprueba que cumplen su hash.
fn copy(file: &File, w: &mut dyn Write, name: &str, offset: u64, size: u64, hash: &[u8; 16]) -> Result<()> {
    let mut state = xxhash_rust::xxh3::Xxh3::new();
    let mut buf = vec![0u8; COPY_BYTES.min(size) as usize];
    let mut done = 0;
    while done < size {
        let n = COPY_BYTES.min(size - done) as usize;
        file.read_exact_at(&mut buf[..n], offset + done)?;
        state.update(&buf[..n]);
        w.write_all(&buf[..n])?;
        done += n as u64;
    }
    ensure!(state.digest128().to_le_bytes() == *hash, "{name}: los bytes de origen no cumplen su hash");
    Ok(())
}

pub fn requantize(from: &Path, to: &Path, spec: &str, commit: &str) -> Result<Report> {
    ensure!(!to.exists(), "{} ya existe", to.display());
    let part = to.with_extension("part");
    let report = write(from, &part, spec, commit).inspect_err(|_| { let _ = std::fs::remove_file(&part); })?;
    std::fs::rename(&part, to)?;
    Ok(report)
}

fn write(from: &Path, part: &Path, spec: &str, commit: &str) -> Result<Report> {
    let levels = Levels::parse(spec)?;
    let source = open(from)?;
    let file = File::open(from)?;
    let mut md: Metadata = source.metadata.clone();
    let mut touched = Vec::new();
    let mut saved = 0;
    for t in &mut md.tensors {
        if !wanted(t, &levels)? { continue; }
        let elements = t.shape.iter().product();
        let bytes = Metadata::bytes_for("hq8", elements).with_context(|| format!("{}: forma no divisible", t.name))?;
        saved += t.size - bytes;
        t.dtype = "hq8".into();
        t.size = bytes;
        touched.push(t.name.clone());
    }
    ensure!(!touched.is_empty(), "«{spec}» no cambia ningún tensor: no hay matrices en FP16 de esos grupos");

    let mut builder = Builder::create(part)?;
    let mut order: Vec<usize> = (0..md.components.len()).collect();
    order.sort_by_key(|&c| md.components[c].payload_offset);
    for c in order {
        let component = md.components[c].clone();
        if component.payload_size == 0 { continue; }
        let range = component.first_tensor as usize..(component.first_tensor + component.tensor_count) as usize;
        if range.is_empty() {
            let (at, _) = builder.payload(component.payload_size, component.alignment.into(), |w| {
                copy(&file, w, &component.name, component.payload_offset, component.payload_size, &component.bytes_hash)
            })?;
            md.components[c].payload_offset = at;
            continue;
        }
        let mut tensors: Vec<usize> = range.collect();
        tensors.sort_by_key(|&i| source.metadata.tensors[i].offset);
        let mut layout = Vec::with_capacity(tensors.len());
        let mut end = 0;
        for &i in &tensors { let at = align_up(end, TENSOR_ALIGN); layout.push(at); end = at + md.tensors[i].size; }
        let mut hashes = Vec::with_capacity(tensors.len());
        let (at, _) = builder.payload(end, component.alignment.into(), |w| {
            let mut written = 0;
            for (&i, &at) in tensors.iter().zip(&layout) {
                w.write_all(&vec![0u8; (at - written) as usize])?;
                let (old, new) = (&source.metadata.tensors[i], &md.tensors[i]);
                let mut hashing = Hashing { inner: &mut *w, state: xxhash_rust::xxh3::Xxh3::new(), written: 0 };
                if old.dtype == new.dtype {
                    copy(&file, &mut hashing, &old.name, old.offset, old.size, &old.hash)?;
                } else {
                    let mut raw = Vec::with_capacity(old.size as usize);
                    copy(&file, &mut raw, &old.name, old.offset, old.size, &old.hash)?;
                    let values: Vec<f32> = raw.chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32()).collect();
                    hashing.write_all(&crate::hqs::hq8::quantize_hq8(&values))?;
                }
                ensure!(hashing.written == new.size, "{}: {} bytes escritos, {} previstos", new.name, hashing.written, new.size);
                hashes.push(hashing.state.digest128().to_le_bytes());
                written = at + new.size;
            }
            Ok(())
        })?;
        for ((&i, &offset), hash) in tensors.iter().zip(&layout).zip(hashes) {
            md.tensors[i].offset = at + offset;
            md.tensors[i].hash = hash;
        }
        let removed: u64 = tensors.iter().map(|&i| source.metadata.tensors[i].size - md.tensors[i].size).sum();
        md.components[c].payload_offset = at;
        md.components[c].payload_size = end;
        md.components[c].weight_bytes -= removed;
    }
    // Los compuestos entran en la identidad: hacen falta antes de apuntarla en el paso.
    for c in 0..md.components.len() { md.components[c].composite = md.composite(&md.components[c]); }
    let changed = touched.len();
    md.provenance.push(Step { kind: step::REQUANTIZE, state: step::COMPLETE, tool: "hnf10 requantize".into(),
        version: env!("CARGO_PKG_VERSION").into(), commit: commit.into(), input: source.header.identity, output: md.identity(),
        calibration: String::new(), touched, params: vec![Property { key: "levels".into(), value: Value::Str(spec.into()) }] });
    let header = builder.finish(md)?;
    Ok(Report { changed, saved, identity: header.identity })
}
