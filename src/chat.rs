//! Las marcas del chat de Gemma 4 y la de imagen de la familia Qwen3.5, guardadas como
//! propiedades `chat_*` (docs/HNFV10.md §10). Las demás de Qwen están en `qwen35::chat_marks`.
//! Cada marca se comprueba contra la plantilla Jinja del checkpoint: si la plantilla no la
//! escribe, mejor parar que guardar otra.
use crate::metadata::{Metadata, Property, Value};
use anyhow::{ensure, Context, Result};
use std::path::Path;

/// Lo que la plantilla de la familia Qwen3.5 (también el 3.6 y el Qwen4) escribe donde va una
/// imagen. Su `tokenizer_config.json` no lo trae, así que sale de aquí y se comprueba contra la
/// plantilla. No tiene audio.
pub const QWEN_IMAGE: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// Las marcas de Gemma 4 (E2B, E4B, 12B y el 26B), las que lee el motor. Salen del
/// `tokenizer_config.json` del checkpoint, que las nombra, y se comprueban contra la plantilla:
///
/// | propiedad | clave del tokenizer_config | valor |
/// |---|---|---|
/// | `chat_turn_open`, `chat_turn_close` | `sot_token`, `eot_token` | `<\|turn>`, `<turn\|>` |
/// | `chat_think_open`, `chat_think_close` | `soc_token`, `eoc_token` | `<\|channel>`, `<channel\|>` |
/// | `chat_image`, `chat_audio` | `image_token`, `audio_token` | `<\|image\|>`, `<\|audio\|>` |
/// | `chat_assistant_role` | (de la plantilla) | `model` |
/// | `chat_assistant_thinking` | | vacía |
/// | `chat_assistant_no_thinking` | (de la plantilla) | `<\|channel>thought\n<channel\|>` en el 12B; vacía en E2B y E4B |
///
/// Sin `chat_system_*`: el `<|think|>` de Gemma no es un turno propio, va dentro del primer
/// turno `system`, y de eso se encarga el motor. Las `chat_assistant_*` van, aunque vacías,
/// porque una clave que falta quiere decir «la de Qwen3.5».
pub fn gemma4_marks(template: &[u8], tokenizer_config: &serde_json::Value) -> Result<Vec<(&'static str, Value)>> {
    let text = String::from_utf8_lossy(template);
    let mut marks = Vec::new();
    for (key, token) in [("chat_turn_open", "sot_token"), ("chat_turn_close", "eot_token"),
                         ("chat_think_open", "soc_token"), ("chat_think_close", "eoc_token"),
                         ("chat_image", "image_token"), ("chat_audio", "audio_token")] {
        let value = tokenizer_config[token].as_str().with_context(|| format!("el tokenizer_config.json no trae {token}"))?;
        ensure!(text.contains(value), "la plantilla no escribe {value} ({token}): la marca no sería la suya");
        marks.push((key, Value::Str(value.into())));
    }
    // El rol de la respuesta no está en el tokenizer_config: es el que la plantilla abre.
    let open = tokenizer_config["sot_token"].as_str().unwrap_or_default();
    ensure!(text.contains(&format!("'{open}model\\n'")), "la plantilla no abre la respuesta con {open}model");
    marks.push(("chat_assistant_role", Value::Str("model".into())));
    // Con pensamiento, Gemma lo pide con `<|think|>` en el system, no al empezar la respuesta.
    marks.push(("chat_assistant_thinking", Value::Str(String::new())));
    let think = (tokenizer_config["soc_token"].as_str().unwrap_or_default(), tokenizer_config["eoc_token"].as_str().unwrap_or_default());
    marks.push(("chat_assistant_no_thinking", Value::Str(no_thinking_start(&text, think)?)));
    Ok(marks)
}

/// Lo que la plantilla de Gemma escribe tras abrir la respuesta cuando no se piensa: el bloque
/// `{%- if not enable_thinking -%}` del final, dentro de `add_generation_prompt`. El 12B pone ahí
/// un pensamiento vacío (`<|channel>thought\n<channel|>`); el E2B y el E4B, nada. Lo que haya
/// tiene que ser un pensamiento entero, entre las marcas `think`, o la conversión para.
fn no_thinking_start(template: &str, think: (&str, &str)) -> Result<String> {
    let Some(at) = template.rfind("if add_generation_prompt") else { return Ok(String::new()) };
    let tail = &template[at..];
    let Some(at) = tail.find("if not enable_thinking") else { return Ok(String::new()) };
    let block = &tail[at..];
    let end = block.find("endif").context("bloque `if not enable_thinking` sin cerrar en la plantilla")?;
    let block = &block[..end];
    let start = block.find("{{- '").context("el bloque `if not enable_thinking` no escribe un literal")? + 5;
    let len = block[start..].find("' -}}").context("literal sin cerrar en `if not enable_thinking`")?;
    let value = block[start..start + len].replace("\\n", "\n");
    ensure!(!think.0.is_empty() && value.starts_with(think.0) && value.ends_with(think.1),
        "la plantilla abre la respuesta sin pensar con {value:?}, que no es un pensamiento entre {} y {}", think.0, think.1);
    Ok(value)
}

/// El `tokenizer_config.json` de la carpeta del checkpoint.
pub fn tokenizer_config(model: &Path) -> Result<serde_json::Value> {
    let path = model.join("tokenizer_config.json");
    Ok(serde_json::from_slice(&std::fs::read(&path).with_context(|| format!("falta {}", path.display()))?)?)
}

/// Una marca que la plantilla escribe tal cual entre comillas, como `chat_image` en Qwen. Va con
/// o sin visión: es de la plantilla, y si el fichero ve lo dice su componente. Sin plantilla se
/// guarda sin comprobar, como las demás marcas de Qwen.
pub fn mark(key: &'static str, value: &'static str, template: Option<&[u8]>) -> Result<(&'static str, Value)> {
    if let Some(template) = template {
        let text = String::from_utf8_lossy(template);
        ensure!(text.contains(&format!("'{value}'")), "la plantilla no escribe {value} ({key})");
    }
    Ok((key, Value::Str(value.into())))
}

/// Añade las propiedades a la configuración (`config`, el id de su componente).
pub fn push(md: &mut Metadata, config: u32, properties: Vec<(&'static str, Value)>) {
    for (key, value) in properties {
        md.properties.push((config, Property { key: key.into(), value }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GEMMA: &str = r"{{- bos_token -}}{{- '<|turn>system\n' -}}{{- '<|think|>\n' -}}{{- '<turn|>\n' -}}
{{- '<|turn>' + role + '\n' }}{{- '<|channel>thought\n' + thinking_text + '\n<channel|>' -}}{{- '<|image|>' -}}
{{- '<|audio|>' -}}{{- '<|turn>model\n' -}}";

    fn get(marks: &[(&str, Value)], key: &str) -> Option<Value> {
        marks.iter().find(|(k, _)| *k == key).map(|(_, v)| v.clone())
    }

    fn gemma_tokens() -> serde_json::Value {
        serde_json::json!({"sot_token": "<|turn>", "eot_token": "<turn|>", "soc_token": "<|channel>",
            "eoc_token": "<channel|>", "image_token": "<|image|>", "audio_token": "<|audio|>"})
    }

    #[test]
    fn gemma_marks_come_from_the_tokenizer_config() {
        let marks = gemma4_marks(GEMMA.as_bytes(), &gemma_tokens()).unwrap();
        assert_eq!(get(&marks, "chat_turn_open"), Some(Value::Str("<|turn>".into())));
        assert_eq!(get(&marks, "chat_think_close"), Some(Value::Str("<channel|>".into())));
        assert_eq!(get(&marks, "chat_assistant_role"), Some(Value::Str("model".into())));
        assert_eq!(get(&marks, "chat_assistant_no_thinking"), Some(Value::Str("".into())));
        assert_eq!(get(&marks, "chat_image"), Some(Value::Str("<|image|>".into())));
        assert_eq!(get(&marks, "chat_audio"), Some(Value::Str("<|audio|>".into())));
        assert_eq!(get(&marks, "chat_system_thinking"), None);
        // El 12B abre la respuesta sin pensar con un pensamiento vacío; una apertura que no es un
        // pensamiento entero para la conversión.
        let twelve = format!("{GEMMA}{{%- if add_generation_prompt -%}}{{{{- '<|turn>model\\n' -}}}}\
            {{%- if not enable_thinking -%}}{{{{- '<|channel>thought\\n<channel|>' -}}}}{{%- endif -%}}{{%- endif -%}}");
        let marks = gemma4_marks(twelve.as_bytes(), &gemma_tokens()).unwrap();
        assert_eq!(get(&marks, "chat_assistant_no_thinking"), Some(Value::Str("<|channel>thought\n<channel|>".into())));
        assert_eq!(get(&marks, "chat_assistant_thinking"), Some(Value::Str("".into())));
        let odd = twelve.replace("'<|channel>thought\\n<channel|>'", "'<|channel>thought\\n'");
        assert!(gemma4_marks(odd.as_bytes(), &gemma_tokens()).is_err());
        // Una marca que la plantilla no escribe, o que el tokenizer_config no trae, para la conversión.
        let mut other = gemma_tokens();
        other["image_token"] = "<|imagen|>".into();
        assert!(gemma4_marks(GEMMA.as_bytes(), &other).is_err());
        other.as_object_mut().unwrap().remove("image_token");
        assert!(gemma4_marks(GEMMA.as_bytes(), &other).is_err());
        assert!(gemma4_marks(b"<|im_start|> <|im_end|>", &gemma_tokens()).is_err());
    }

    #[test]
    fn the_qwen_image_mark_is_checked() {
        assert!(mark("chat_image", QWEN_IMAGE, Some(GEMMA.as_bytes())).is_err());
        assert!(mark("chat_image", QWEN_IMAGE, Some(b"{{- '<|vision_start|><|image_pad|><|vision_end|>' -}}")).is_ok());
        assert!(mark("chat_image", QWEN_IMAGE, None).is_ok());
    }
}
