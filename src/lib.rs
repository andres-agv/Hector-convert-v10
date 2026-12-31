//! HNFv10: contenedor de HELIOS y su conversor. Ver docs/HNFV10.md.
#![recursion_limit = "256"]

// Contenedor HNFv10.
pub mod format;
pub mod lora;
pub mod metadata;
pub mod file;
pub mod pio;
pub mod edit;
pub mod requantize;
pub mod migrate;
pub mod convert;
pub mod fixtures;
pub mod vision;
pub mod chat;
pub mod sampling;
pub mod gemma4_dense;
pub mod qwen35;
pub mod minicpm5;
pub mod flux2;
pub mod qimage21;
pub mod qimage2512;
pub mod wan22;
pub mod wan22_lora;
pub mod inkling2;
pub mod inkling2_vision;
pub mod glimmer;
pub mod glimmer_parts;

// Traídos de helios_convert_v9.1 en 79835e4 (rama gemma4-26b-moe): codificadores HQS, mapeo
// de modelos, safetensors, tokenizer HTF3, configuración binaria y plan de Gemma 4 MoE. Desde
// aquí evolucionan en el v10; el v9.1 queda como pieza histórica y no se vuelve a tocar.
pub mod base_id;
pub mod dictionary;
pub mod hints;
pub mod hqs;
pub mod htf;
pub mod mapping;
pub mod moe_experimental;
pub mod safetensor;

pub use safetensor::SafetensorReader;
