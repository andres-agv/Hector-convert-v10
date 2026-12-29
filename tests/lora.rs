//! LoRA de la cabeza guardada en un HNF: ida y vuelta, sustituir, quitar y lo que se rechaza.
use helios_convert_v10::file::{open, verify_tensors, Builder};
use helios_convert_v10::format::xxh3_128;
use helios_convert_v10::lora::{add, read_peft, remove};
use helios_convert_v10::metadata::{kind, Component, Metadata, Tensor};
use helios_convert_v10::pio::FileExt;
use std::path::{Path, PathBuf};

fn temp(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("hnf10-lora-{}-{name}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_dir_all(&path);
    path
}

/// Un modelo que es solo una cabeza de 6 palabras y ancho 4.
fn model(path: &Path) {
    let mut b = Builder::create(path).unwrap();
    let head: Vec<u8> = (0..48u8).collect();
    let (offset, _) = b.payload(48, 4096, |w| { w.write_all(&head)?; Ok(()) }).unwrap();
    let mut md = Metadata::default();
    md.tensors.push(Tensor { name: "text.lm_head.weight".into(), component: 1, layer: -1, dtype: "fp16".into(), shape: vec![6, 4], logical_last: 4,
        offset, size: 48, experts: 0, hash: xxh3_128(&head), source: "lm_head.weight".into(), source_hash: 0 });
    md.components.push(Component { id: 1, kind: kind::TEXT, required: true, name: "texto".into(), payload_offset: offset, payload_size: 48,
        alignment: 4096, weight_bytes: 48, memory: None, first_tensor: 0, tensor_count: 1, depends_on: None, composite: [0; 16], bytes_hash: [0; 16] });
    b.finish(md).unwrap();
}

fn adapter(name: &str, config: &str, matrices: &[(&str, [usize; 2])]) -> PathBuf {
    let dir = temp(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("adapter_config.json"), config).unwrap();
    let (mut entries, mut data) = (serde_json::Map::new(), Vec::new());
    for (tensor, shape) in matrices {
        let begin = data.len();
        for i in 0..shape[0] * shape[1] { data.extend_from_slice(&(i as f32 + 1.0).to_le_bytes()); }
        entries.insert(tensor.to_string(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [begin, data.len()]}));
    }
    let header = serde_json::Value::Object(entries).to_string();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&data);
    std::fs::write(dir.join("adapter_model.safetensors"), file).unwrap();
    dir
}

const DOWN: &str = "base_model.model.lm_head.lora_A.weight";
const UP: &str = "base_model.model.lm_head.lora_B.weight";

#[test]
fn add_replace_and_remove() {
    let path = temp("modelo.hnf");
    model(&path);
    let before = open(&path).unwrap();
    let lora = read_peft(&adapter("buena", r#"{"r":2,"lora_alpha":1,"bias":"none","modules_to_save":[]}"#, &[(DOWN, [2, 4]), (UP, [6, 2])])).unwrap();
    assert_eq!((lora.rank, lora.scale), (2, 0.5));
    for name in ["una", "otra"] {
        add(&path, &lora, name, "prueba, MIT", "").unwrap();
        let now = open(&path).unwrap();
        let found: Vec<_> = now.metadata.components.iter().filter(|c| c.kind == kind::LORA).collect();
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].name.as_str(), found[0].required, found[0].tensor_count), (name, false, 0));
        assert_eq!(now.metadata.tensors, before.metadata.tensors);
        assert!(verify_tensors(&path, &now.metadata).unwrap().is_empty());
        // El safetensors de dentro: la primera matriz tal cual y la segunda por la escala.
        let mut bytes = vec![0u8; found[0].payload_size as usize];
        std::fs::File::open(&path).unwrap().read_exact_at(&mut bytes, found[0].payload_offset).unwrap();
        let data = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let value = |i: usize| half::f16::from_le_bytes([bytes[data + 2 * i], bytes[data + 2 * i + 1]]).to_f32();
        assert_eq!((value(0), value(7), value(8), value(19)), (1.0, 8.0, 0.5, 6.0));
        assert_eq!(bytes.len(), data + 2 * (8 + 12));
    }
    remove(&path, "").unwrap();
    let after = open(&path).unwrap();
    assert_eq!(after.header.identity, before.header.identity);
    assert_eq!(after.metadata.provenance.len(), 3);
    assert!(remove(&path, "").is_err());
}

#[test]
fn what_it_refuses() {
    let good = r#"{"r":2,"lora_alpha":2}"#;
    let both = [(DOWN, [2, 4]), (UP, [6, 2])];
    let layer = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight";
    for (name, config, matrices) in [
        ("dora", r#"{"r":2,"lora_alpha":2,"use_dora":true}"#, both.to_vec()),
        ("rango", r#"{"r":3,"lora_alpha":2}"#, both.to_vec()),
        ("sin-alpha", r#"{"r":2}"#, both.to_vec()),
        ("sesgo", r#"{"r":2,"lora_alpha":2,"bias":"all"}"#, both.to_vec()),
        ("media", good, vec![(DOWN, [2, 4])]),
        ("capas", good, vec![(DOWN, [2, 4]), (UP, [6, 2]), (layer, [2, 4])]),
    ] {
        assert!(read_peft(&adapter(name, config, &matrices)).is_err(), "«{name}» debería rechazarse");
    }
    // De otro modelo: el fichero no se toca.
    let path = temp("otro.hnf");
    model(&path);
    let bytes = std::fs::read(&path).unwrap();
    let wrong = read_peft(&adapter("vocabulario", good, &[(DOWN, [2, 4]), (UP, [7, 2])])).unwrap();
    assert!(add(&path, &wrong, "x", "", "").is_err());
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
}
