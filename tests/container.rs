//! Contenedor HNFv10: ida y vuelta, cortes simulados, estado «en curso» y validación.
use helios_convert_v10::file::{open, open_for_repair, verify_tensors, Builder, Session};
use helios_convert_v10::format::{Header, State, HEADER_SIZE};
use helios_convert_v10::metadata::{kind, step, Component, Metadata, MemoryFormula, Property, Step, Tensor, Value};
use std::fs::OpenOptions;
use helios_convert_v10::pio::FileExt;
use std::path::PathBuf;

fn temp(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("hnf10-{}-{name}.hnf", std::process::id()));
    let _ = std::fs::remove_file(&path);
    path
}

fn component(id: u32, kind: u32, name: &str, offset: u64, size: u64, first: u32, count: u32, bytes_hash: [u8; 16]) -> Component {
    Component { id, kind, required: true, name: name.into(), payload_offset: offset, payload_size: size, alignment: 4096,
        weight_bytes: size, memory: None, first_tensor: first, tensor_count: count, depends_on: None,
        composite: [0; 16], bytes_hash }
}

/// Un texto con dos tensores (uno MoE de 4 expertos) y una configuración sin tensores.
fn sample(path: &PathBuf) -> Metadata {
    let mut b = Builder::create(path).unwrap();
    let a: Vec<u8> = (0..1000u32).map(|i| i as u8).collect();
    let e: Vec<u8> = (0..4096u32).map(|i| (i * 7) as u8).collect();
    let (text_offset, _) = b.payload(5096, 4096, |w| { w.write_all(&a)?; w.write_all(&e)?; Ok(()) }).unwrap();
    let config = b"TNIH-config".to_vec();
    let (config_offset, config_hash) = b.payload(config.len() as u64, 4096, |w| { w.write_all(&config)?; Ok(()) }).unwrap();
    let tensor = |name: &str, offset: u64, size: u64, bytes: &[u8], experts: u32, shape: Vec<u64>| Tensor {
        name: name.into(), component: 1, layer: 0, dtype: "fp16".into(), logical_last: *shape.last().unwrap(), shape,
        offset, size, experts, hash: helios_convert_v10::format::xxh3_128(bytes), source: format!("model.{name}"), source_hash: 7 };
    let mut md = Metadata::default();
    md.tensors.push(tensor("text.layer0.attn.q_proj.weight", text_offset, 1000, &a, 0, vec![20, 25]));
    md.tensors.push(tensor("text.layer0.moe.experts.down.weight", text_offset + 1000, 4096, &e, 4, vec![4, 16, 32]));
    md.components.push(component(1, kind::TEXT, "texto", text_offset, 5096, 0, 2, [0; 16]));
    md.components.push(component(2, kind::CONFIG, "configuración", config_offset, config.len() as u64, 2, 0, config_hash));
    md.memory.push(MemoryFormula { fixed: 1 << 20, terms: vec![(1, 1, 4096.0), (3, 2, 32.0)], maxima: vec![(1, 16384), (3, 4096)] });
    md.components[0].memory = Some(0);
    md.properties.push((2, Property { key: "final_logit_softcapping".into(), value: Value::Real(30.0) }));
    md.provenance.push(Step { kind: step::CONVERT, state: step::COMPLETE, tool: "prueba".into(), version: "0".into(), commit: "-".into(),
        input: [1; 16], output: [2; 16], calibration: String::new(), touched: vec![], params: vec![Property { key: "dense".into(), value: Value::Str("hq8".into()) }] });
    b.finish(md.clone()).unwrap();
    open(path).unwrap().metadata
}


#[test]
fn round_trip_and_tensor_hashes() {
    let path = temp("ida");
    let md = sample(&path);
    let opened = open(&path).unwrap();
    assert_eq!(opened.slot, 0);
    assert_eq!(opened.metadata, md);
    assert_eq!(md.properties[0].1.value, Value::Real(30.0));
    assert!(verify_tensors(&path, &md).unwrap().is_empty());
    // Un byte cambiado en los pesos solo lo encuentra la verificación profunda.
    let f = OpenOptions::new().write(true).open(&path).unwrap();
    f.write_all_at(&[0xEE], md.tensors[1].offset + 10).unwrap();
    assert!(open(&path).is_ok());
    assert_eq!(verify_tensors(&path, &md).unwrap(), vec![md.tensors[1].name.clone()]);
    // Un byte cambiado en un recurso (la configuración) lo rechaza ya la apertura.
    f.write_all_at(&[0xEE], md.components[1].payload_offset + 3).unwrap();
    let error = open(&path).err().expect("un recurso dañado debe rechazarse");
    assert!(error.to_string().contains("no cuadra con su hash"));
}

#[test]
fn commit_switches_slot_and_falls_back_on_damage() {
    let path = temp("corte");
    let md = sample(&path);
    let first = open(&path).unwrap();
    let mut sealed = md.clone();
    sealed.provenance.push(Step { kind: step::SEAL, state: step::COMPLETE, tool: "seal".into(), version: "0".into(), commit: "-".into(),
        input: first.header.identity, output: first.header.identity, calibration: String::new(), touched: vec![], params: vec![] });
    Session::begin(&path).unwrap().commit(sealed.clone(), State::Complete).unwrap();
    let second = open(&path).unwrap();
    assert_eq!((second.slot, second.header.sequence), (1, 2));
    assert_eq!(second.metadata.provenance.len(), 2);
    // La procedencia no cambia la identidad.
    assert_eq!(second.header.identity, first.header.identity);

    // Cabecera B rota: manda otra vez la A.
    let f = OpenOptions::new().write(true).open(&path).unwrap();
    f.write_all_at(&[0xFF; 4], HEADER_SIZE as u64 + 100).unwrap();
    let back = open(&path).unwrap();
    assert_eq!((back.slot, back.metadata.provenance.len()), (0, 1));

    // Metadatos nuevos cortados a medias: la cabecera que los apunta deja de valer.
    let path = temp("cortados");
    let md = sample(&path);
    let first = open(&path).unwrap();
    let _ = first;
    Session::begin(&path).unwrap().commit(md.clone(), State::Complete).unwrap();
    let len = std::fs::metadata(&path).unwrap().len();
    OpenOptions::new().write(true).open(&path).unwrap().set_len(len - 10).unwrap();
    assert_eq!(open(&path).unwrap().header.sequence, 1);
}

#[test]
fn in_progress_rejects_even_with_an_older_complete_header() {
    let path = temp("encurso");
    let md = sample(&path);
    let first = open(&path).unwrap();
    let mut pending = md.clone();
    pending.provenance.push(Step { kind: step::REFINE, state: step::IN_PROGRESS, tool: "hnf_refine".into(), version: "0".into(),
        commit: "-".into(), input: first.header.identity, output: [0; 16], calibration: "fnv".into(),
        touched: vec![md.tensors[1].name.clone()], params: vec![] });
    Session::begin(&path).unwrap().commit(pending, State::InProgress).unwrap();
    let error = open(&path).err().unwrap().to_string();
    assert!(error.contains("en curso"), "{error}");
    let (newest, previous) = open_for_repair(&path).unwrap();
    assert_eq!(newest.header.state, State::InProgress);
    assert_eq!(previous.unwrap().header.state, State::Complete);
    // Una sesión normal no puede empezar sobre un «en curso»; solo la de reparación, que
    // parte de la cabecera vigente y es la única que puede cerrarlo.
    assert!(Session::begin(&path).err().unwrap().to_string().contains("en curso"));
    let mut repair = Session::begin_repair(&path).unwrap();
    assert_eq!(repair.current().header.sequence, 2);
    repair.commit(md.clone(), State::Complete).unwrap();
    drop(repair);                                   // en Windows el cerrojo impide leer con otro handle
    assert_eq!(open(&path).unwrap().header.sequence, 3);
}

/// Hallazgo de GPT: una confirmación hecha con un estado antiguo tapaba un «en curso».
#[test]
fn stale_or_concurrent_commits_are_rejected() {
    let path = temp("antigua");
    let md = sample(&path);
    // Dos sesiones a la vez: la segunda no consigue el cerrojo.
    let mut writer = Session::begin(&path).unwrap();
    assert!(Session::begin(&path).err().unwrap().to_string().contains("otro proceso"));
    // Alguien que se salta el cerrojo deja una cabecera más nueva: la sesión lo detecta.
    let current = writer.current().header.clone();
    let newer = Header { sequence: current.sequence + 5, ..current };
    #[cfg(not(windows))]
    OpenOptions::new().write(true).open(&path).unwrap().write_all_at(&newer.to_bytes(), HEADER_SIZE as u64).unwrap();
    // En Windows el cerrojo es obligatorio: otro handle no puede saltárselo. Se simula con el
    // handle de la propia sesión, que es lo que comprueba `commit` al releer el disco.
    #[cfg(windows)]
    {
        assert!(OpenOptions::new().write(true).open(&path).unwrap().write_all_at(&newer.to_bytes(), HEADER_SIZE as u64).is_err());
        writer.file().write_all_at(&newer.to_bytes(), HEADER_SIZE as u64).unwrap();
    }
    let error = writer.commit(md.clone(), State::Complete).err().unwrap().to_string();
    assert!(error.contains("ya no es la de esta sesión"), "{error}");
    drop(writer);

    // El caso reproducido: «en curso», pesos a medias y luego cerrar con el estado viejo.
    let path = temp("encurso-antigua");
    let md = sample(&path);
    let mut refine = Session::begin(&path).unwrap();
    refine.commit(md.clone(), State::InProgress).unwrap();
    refine.file().write_all_at(&[0xAB; 64], md.tensors[1].offset).unwrap();
    drop(refine);                                   // corte antes de cerrar
    assert!(open(&path).is_err());
    assert!(Session::begin(&path).is_err());        // nadie confirma encima con el estado viejo
}

#[test]
fn validation_catches_structural_errors() {
    let path = temp("valida");
    let md = sample(&path);
    let offset = open(&path).unwrap().header.metadata_offset;
    let mut overlap = md.clone();
    overlap.tensors[1].offset -= 1;
    overlap.components[0].composite = overlap.composite(&overlap.components[0]);
    assert!(overlap.validate(offset).unwrap_err().to_string().contains("solapan"));
    let mut stale = md.clone();
    stale.tensors[0].hash[0] ^= 1;
    assert!(stale.validate(offset).unwrap_err().to_string().contains("compuesto"));
    let mut unknown = md.clone();
    unknown.components[1].kind = 99;
    assert!(unknown.validate(offset).is_err());
    unknown.components[1].required = false;
    assert!(unknown.validate(offset).is_ok());
    // Hallazgo de GPT: un tensor fuera de todo rango de componente y fuera del fichero.
    let mut orphan = md.clone();
    let mut extra = md.tensors[0].clone();
    extra.name = "huérfano".into();
    extra.offset = 1 << 40;
    orphan.tensors.push(extra);
    assert!(orphan.validate(offset).unwrap_err().to_string().contains("rangos"));
    let mut twice = md.clone();
    twice.components[1].first_tensor = 0;
    twice.components[1].tensor_count = 1;
    assert!(twice.validate(offset).is_err());
    // Hallazgo de GPT: fórmulas de memoria sin validar.
    for bad in [vec![(1, 1, f64::NAN)], vec![(1, 1, -1.0)], vec![(9, 1, 1.0)], vec![(2, 1, 1.0)], vec![(1, 7, 1.0)]] {
        let mut memory = md.clone();
        memory.memory[0].terms = bad.clone();
        assert!(memory.validate(offset).is_err(), "{bad:?}");
    }
    let mut zero = md.clone();
    zero.memory[0].maxima.push((1, 5));
    assert!(zero.validate(offset).unwrap_err().to_string().contains("repetido"));
    let mut experts = md.clone();
    experts.tensors[1].experts = 3;
    assert!(experts.validate(offset).unwrap_err().to_string().contains("expertos"));
}

#[test]
fn edit_seal_and_repair() {
    use helios_convert_v10::edit::{begin_edit, repair, seal};
    let base = temp("edit-base");
    let md = sample(&base);
    let moe = md.tensors[1].clone();
    // Edición completa: los pesos del tensor tocado cambian y el sellado lo deja válido.
    let to = temp("edit-ok");
    assert_eq!(begin_edit(&base, &to, "prueba", &[".moe.experts."], step::REFINE).unwrap(), 1);
    assert!(open(&to).is_err());
    OpenOptions::new().write(true).open(&to).unwrap().write_all_at(&[7u8; 32], moe.offset).unwrap();
    assert_eq!(seal(&to, vec![], "fnv").unwrap(), 1);
    let sealed = open(&to).unwrap();
    assert!(verify_tensors(&to, &sealed.metadata).unwrap().is_empty());
    assert_ne!(sealed.metadata.tensors[1].hash, moe.hash);
    assert_eq!(sealed.metadata.provenance.last().unwrap().state, step::COMPLETE);
    assert_ne!(sealed.header.identity, open(&base).unwrap().header.identity);
    // Un tensor que no estaba en la edición no puede cambiar.
    let to = temp("edit-ajeno");
    begin_edit(&base, &to, "prueba", &[".moe.experts."], step::REFINE).unwrap();
    OpenOptions::new().write(true).open(&to).unwrap().write_all_at(&[7u8; 8], md.tensors[0].offset).unwrap();
    assert!(seal(&to, vec![], "").unwrap_err().to_string().contains("sin estar entre"));
    // Corte sin tocar pesos: la reparación cancela el paso y el fichero vuelve a abrirse.
    let to = temp("edit-cancel");
    begin_edit(&base, &to, "prueba", &[".moe.experts."], step::REFINE).unwrap();
    repair(&to).unwrap();
    assert_eq!(open(&to).unwrap().metadata.provenance.last().unwrap().state, step::CANCELLED);
    // Corte con pesos ya escritos: no se puede volver atrás.
    let to = temp("edit-medias");
    begin_edit(&base, &to, "prueba", &[".moe.experts."], step::REFINE).unwrap();
    OpenOptions::new().write(true).open(&to).unwrap().write_all_at(&[9u8; 16], moe.offset).unwrap();
    assert!(repair(&to).is_err());
    assert!(open(&to).is_err());
}

/// Hallazgos de GPT: recursos sin tensores en seal/repair e índice con duplicados o geometría rota.
#[test]
fn seal_checks_resources_and_index_checks_geometry() {
    use helios_convert_v10::edit::{begin_edit, repair, seal};
    let base = temp("recursos");
    let md = sample(&base);
    let config = md.components.iter().find(|c| c.kind == kind::CONFIG).unwrap().clone();
    let to = temp("recursos-seal");
    begin_edit(&base, &to, "prueba", &[".moe.experts."], step::REFINE).unwrap();
    OpenOptions::new().write(true).open(&to).unwrap().write_all_at(b"X", config.payload_offset).unwrap();
    assert!(seal(&to, vec![], "").unwrap_err().to_string().contains("recurso"));
    assert!(repair(&to).unwrap_err().to_string().contains("recurso"));
    assert!(open(&to).is_err());

    let offset = open(&base).unwrap().header.metadata_offset;
    let mut twice = md.clone();
    twice.tensors[1].name = twice.tensors[0].name.clone();
    assert!(twice.validate(offset).unwrap_err().to_string().contains("repetido"));
    let mut shape = md.clone();
    shape.tensors[0].shape = vec![20, 26];
    assert!(shape.validate(offset).unwrap_err().to_string().contains("se esperaban"));
    let mut dtype = md.clone();
    dtype.tensors[0].dtype = "fp7".into();
    assert!(dtype.validate(offset).unwrap_err().to_string().contains("desconocido"));
    let mut logical = md.clone();
    logical.tensors[0].logical_last = 99;
    assert!(logical.validate(offset).unwrap_err().to_string().contains("lógicas"));
}

/// `requantize` cambia solo los mezcladores en FP16: lo demás, incluidos los recursos, sale igual.
#[test]
fn requantize_changes_only_the_fp16_mixers() {
    use helios_convert_v10::{format::xxh3_128, hqs::hq8::quantize_hq8, requantize::requantize};
    let (from, to) = (temp("mezcladores"), temp("mezcladores-hq8"));
    let values: Vec<f32> = (0..2 * 512).map(|i| half::f16::from_f32((i as f32 * 0.37).sin() * 0.03).to_f32()).collect();
    let mixer: Vec<u8> = values.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect();
    let quantized: Vec<u8> = (0..272u32).map(|i| (i * 5) as u8).collect();
    let norm: Vec<u8> = (0..1024u32).map(|i| (i * 3) as u8).collect();
    let vision: Vec<u8> = (0..1024u32).map(|i| (i * 11) as u8).collect();
    let template = b"plantilla".to_vec();
    // (nombre, dtype, forma, bytes, offset dentro del payload)
    let text = [("text.layer0.hc_attn.down.weight", "fp16", vec![2, 512], &mixer, 0),
        ("text.layer0.hc_attn.norm.weight", "fp16", vec![512], &norm, 4096),
        ("text.layer0.mlp.down.weight", "hq8", vec![1, 256], &quantized, 8192)];
    let mut b = Builder::create(&from).unwrap();
    let (at, _) = b.payload(8192 + 272, 4096, |w| {
        w.write_all(&mixer)?; w.write_all(&vec![0; 4096 - mixer.len()])?;
        w.write_all(&norm)?; w.write_all(&vec![0; 4096 - norm.len()])?;
        w.write_all(&quantized)?; Ok(())
    }).unwrap();
    let (template_at, template_hash) = b.payload(template.len() as u64, 4096, |w| { w.write_all(&template)?; Ok(()) }).unwrap();
    let (vision_at, _) = b.payload(1024, 4096, |w| { w.write_all(&vision)?; Ok(()) }).unwrap();
    let tensor = |name: &str, component, dtype: &str, shape: Vec<u64>, bytes: &[u8], offset| Tensor { name: name.into(), component,
        layer: 0, dtype: dtype.into(), logical_last: *shape.last().unwrap(), shape, offset, size: bytes.len() as u64, experts: 0,
        hash: xxh3_128(bytes), source: name.into(), source_hash: 1 };
    let mut md = Metadata::default();
    for (name, dtype, shape, bytes, offset) in &text { md.tensors.push(tensor(name, 1, dtype, shape.clone(), bytes, at + offset)); }
    md.tensors.push(tensor("vision.layer0.up.weight", 3, "fp16", vec![2, 256], &vision, vision_at));
    md.components.push(component(1, kind::TEXT, "texto", at, 8192 + 272, 0, 3, [0; 16]));
    md.components.push(component(2, kind::TEMPLATE, "plantilla", template_at, template.len() as u64, 3, 0, template_hash));
    md.components.push(component(3, kind::VISION, "visión", vision_at, 1024, 3, 1, [0; 16]));
    md.properties.push((1, Property { key: "hc_count".into(), value: Value::Int(4) }));
    b.finish(md).unwrap();
    let before = open(&from).unwrap();

    let report = requantize(&from, &to, "mixers=hq8", "").unwrap();
    assert_eq!((report.changed, report.saved), (1, 2048 - 4 * 272));
    let after = open(&to).unwrap();
    assert!(verify_tensors(&to, &after.metadata).unwrap().is_empty());
    let mut bytes = vec![0u8; 4 * 272];
    let t = &after.metadata.tensors[0];
    assert_eq!((t.dtype.as_str(), t.size), ("hq8", 4 * 272));
    std::fs::File::open(&to).unwrap().read_exact_at(&mut bytes, t.offset).unwrap();
    assert_eq!(bytes, quantize_hq8(&values));
    for (old, new) in before.metadata.tensors.iter().zip(&after.metadata.tensors).skip(1) {
        assert_eq!((&old.name, &old.dtype, &old.shape, old.hash), (&new.name, &new.dtype, &new.shape, new.hash));
    }
    assert_eq!(before.metadata.properties, after.metadata.properties);
    assert_eq!(before.metadata.components[1].bytes_hash, after.metadata.components[1].bytes_hash);
    assert_eq!(after.metadata.components[0].weight_bytes, before.metadata.components[0].weight_bytes - report.saved);
    let last = after.metadata.provenance.last().unwrap();
    assert_eq!((last.kind, last.input, last.output), (step::REQUANTIZE, before.header.identity, after.header.identity));

    // Otra vez no hay nada que cambiar, y no queda un fichero a medias.
    let again = temp("mezcladores-otra");
    assert!(requantize(&to, &again, "mixers=hq8", "").is_err());
    assert!(!again.exists() && !again.with_extension("part").exists());
    // Un tensor dañado en el origen no se copia en silencio.
    OpenOptions::new().write(true).open(&from).unwrap().write_all_at(&[0xEE], before.metadata.tensors[2].offset + 5).unwrap();
    let error = requantize(&from, &again, "mixers=hq8", "").err().expect("un origen dañado debe rechazarse");
    assert!(error.to_string().contains("no cumplen su hash") && !again.with_extension("part").exists());
}

#[test]
fn sampling_is_written_in_place_and_leaves_the_weights_alone() {
    use helios_convert_v10::sampling::{parse, set};
    let path = temp("muestreo");
    let mut before = sample(&path);
    // Un modelo de texto lleva tokenizer: sin él se rechaza y el fichero no cambia.
    let untouched = std::fs::read(&path).unwrap();
    let general = parse("temperature=1.0,top_k=20,top_p=0.95").unwrap();
    assert!(set(&path, Some(&general), None, "").is_err());
    assert_eq!(std::fs::read(&path).unwrap(), untouched);
    before.components.push(component(3, kind::TOKENIZER, "tokenizer", 0, 0, 2, 0, [0; 16]));
    Session::begin(&path).unwrap().commit(before, State::Complete).unwrap();

    let old = open(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert!(set(&path, Some(&general), Some(&parse("temperature=0.7").unwrap()), "").unwrap());
    let new = open(&path).unwrap();
    assert_eq!(new.metadata.tensors, old.metadata.tensors);
    assert!(verify_tensors(&path, &new.metadata).unwrap().is_empty());
    // Lo de antes sigue en su sitio: solo cambian las cabeceras y lo añadido al final.
    assert_eq!(std::fs::read(&path).unwrap()[2 * HEADER_SIZE..bytes.len()], bytes[2 * HEADER_SIZE..]);
    let get = |md: &Metadata, key: &str| md.properties.iter().filter(|(_, p)| p.key == key).map(|(c, p)| (*c, p.value.clone())).collect::<Vec<_>>();
    assert_eq!(get(&new.metadata, "sampling_top_k"), [(2, Value::Int(20))]);
    assert_eq!(get(&new.metadata, "sampling_no_thinking_temperature"), [(2, Value::Real(0.7))]);
    assert_eq!(get(&new.metadata, "final_logit_softcapping").len(), 1);
    let last = new.metadata.provenance.last().unwrap();
    assert_eq!((last.kind, last.input, last.output), (step::SAMPLING, old.header.identity, new.header.identity));

    // Repetirlo no escribe nada; cambiar lo general quita lo que ya no está y deja lo otro.
    let size = std::fs::metadata(&path).unwrap().len();
    assert!(!set(&path, Some(&general), None, "").unwrap());
    assert_eq!(std::fs::metadata(&path).unwrap().len(), size);
    assert!(set(&path, Some(&parse("temperature=0.6").unwrap()), None, "").unwrap());
    let last = open(&path).unwrap().metadata;
    assert_eq!(get(&last, "sampling_temperature"), [(2, Value::Real(0.6))]);
    assert!(get(&last, "sampling_top_k").is_empty());
    assert_eq!(get(&last, "sampling_no_thinking_temperature").len(), 1);
}

/// El hash por trozos da lo mismo que el de una pieza, también cuando el tramo no cae en
/// múltiplos del trozo ni empieza en cero.
#[test]
fn range_hasher_matches_one_shot_across_chunks() {
    use helios_convert_v10::file::RangeHasher;
    let path = temp("trozos");
    let bytes: Vec<u8> = (0..(40u32 << 20) + 12345).map(|i| (i ^ (i >> 11)) as u8).collect();
    std::fs::write(&path, &bytes).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    let mut hasher = RangeHasher::new();
    for (offset, size) in [(0usize, 0usize), (7, 1000), (3, 16 << 20), (5, (16 << 20) + 1), (4097, bytes.len() - 4097), (0, 9)] {
        assert_eq!(hasher.hash(&file, offset as u64, size as u64).unwrap(),
            helios_convert_v10::format::xxh3_128(&bytes[offset..offset + size]), "tramo {offset}+{size}");
    }
    assert!(hasher.hash(&file, 10, bytes.len() as u64).is_err(), "leer pasado el final es un error");
    let _ = std::fs::remove_file(&path);
}

/// Varios patrones: se marcan los tensores de todos y se sellan juntos. Un patrón que no toca nada, o vacío, es un
/// error que no deja ninguna copia.
#[test]
fn edit_takes_several_patterns_and_checks_them_before_copying() {
    use helios_convert_v10::edit::{begin_edit, seal};
    let base = temp("patrones");
    let md = sample(&base);
    let to = temp("patrones-ok");
    assert_eq!(begin_edit(&base, &to, "prueba", &[".m", ".attn."], step::REFINE).unwrap(), 2);
    let f = OpenOptions::new().write(true).open(&to).unwrap();
    for t in &md.tensors { f.write_all_at(&[7u8; 32], t.offset).unwrap(); }
    drop(f);
    assert_eq!(seal(&to, vec![], "").unwrap(), 2);
    let sealed = open(&to).unwrap().metadata;
    let step = sealed.provenance.last().unwrap();
    assert_eq!(step.touched, md.tensors.iter().map(|t| t.name.clone()).collect::<Vec<_>>());
    assert_eq!(step.params[0].value, Value::Str(".m,.attn.".into()));

    let to = temp("patrones-mal");
    for (patterns, wanted) in [(vec![".m", ".lin."], ".lin."), (vec![".m", ""], "vacío"), (vec![], "patrón")] {
        let error = begin_edit(&base, &to, "prueba", &patterns, step::REFINE).unwrap_err().to_string();
        assert!(error.contains(wanted), "{error}");
        assert!(!to.exists() && !to.with_extension("part").exists(), "quedó una copia tras: {error}");
    }
    for name in ["patrones", "patrones-ok"] { let _ = std::fs::remove_file(std::env::temp_dir().join(format!("hnf10-{}-{name}.hnf", std::process::id()))); }
}
