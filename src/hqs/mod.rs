// src/hqs/mod.rs
// ============================================================================
// HQS - HELIOS Quantization System
// ============================================================================

pub mod common;
pub mod grid_search;
pub mod compact;
pub mod hq8;
pub mod b32;
pub mod g16;

// Re-exports
pub use common::*;
pub use grid_search::GridConfig;
pub use compact::{quantize_hq31, dequantize_hq31, quantize_hq41, quantize_hq51,
                  quantize_hq42, dequantize_hq42, quantize_hq52, quantize_hq52_weighted, dequantize_hq52,
                  quantize_hq62, dequantize_hq62, hq31_size, hq41_size, hq42_size, hq52_size,
                  hq51_size, hq62_size, HQ31_BLOCK_SIZE, HQ41_BLOCK_SIZE,
                  HQ42_BLOCK_SIZE, HQ51_BLOCK_SIZE, HQ52_BLOCK_SIZE, HQ62_BLOCK_SIZE};
pub use hq8::{quantize_hq8, dequantize_hq8, hq8_size, HQ8_BLOCK_SIZE};

/// Formato de cuantización
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantFormat {
    FP16,
    HQ3K,
    HQ31,  // compacto (header 40B) — 4.25 bits/peso
    HQ41,  // v9.1.1: compacto (header 40B) — 5.25 bits/peso
    HQ51,  // v9.1.1: compacto (header 40B) — 6.25 bits/peso
    // DESCARTADO el 2026-11-02: 2 bits/peso de metadatos y 1,11 % de error frente al
    // 0,56 % de HQ8 con casi los mismos bits. Solo se conserva para leer HNF antiguos
    // y para el laboratorio; ninguna conversión nueva debe emitirlo.
    HQ62,  // 6-bit payload + metadata de 8 bits — 8.25 bpw
    HQ42,  // simétrico, metadata de paso a 5 bits — 4.75 bpw
    HQ52,  // simétrico, metadata de paso a 5 bits — 5.75 bpw
    HQ8,   // simétrico, códigos i8 y subescala u8 por cada 32 — 8.5 bpw (src/hqs/hq8.rs)
}

impl QuantFormat {
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_uppercase().as_str() {
            "FP16" | "FLOAT16" => Some(Self::FP16),
            "HQ3K" | "3BIT" => Some(Self::HQ3K),
            // HQ4K/HQ5K (cabecera 128 B, 8,0 y 9,0 bpw) se retiraron el
            // 2026-08-01: ningun HNF los usaba y obligaban a implementar cada
            // mejora del cuantizador dos veces. Los nombres se conservan
            // apuntando al compacto para no romper lineas de comando: pedir
            // --quant HQ4K produce ahora HQ4.1.
            "HQ4K" | "4BIT" => Some(Self::HQ41),
            "HQ5K" | "5BIT" => Some(Self::HQ51),
            // Hasta el 2026-12-06 los nombres llevaban una K (HQ52K, HQ8K): se siguen aceptando.
            "HQ31" | "HQ31K" | "HQ3.1" | "HQ3.1K" => Some(Self::HQ31),
            "HQ41" | "HQ41K" | "HQ4.1" | "HQ4.1K" => Some(Self::HQ41),
            "HQ51" | "HQ51K" | "HQ5.1" | "HQ5.1K" => Some(Self::HQ51),
            "HQ42" | "HQ42K" | "HQ4.2" | "HQ4.2K" => Some(Self::HQ42),
            "HQ52" | "HQ52K" | "HQ5.2" | "HQ5.2K" => Some(Self::HQ52),
            "HQ8" | "HQ8K" => Some(Self::HQ8),
            _ => None,
        }
    }

    /// Conservada por compatibilidad: los formatos ya son siempre compactos.
    pub fn to_compact(&self) -> Self { *self }

    pub fn code(&self) -> u8 {
        match self {
            Self::FP16 => 0x00,
            Self::HQ3K => 0x01,
            Self::HQ41 => 0x04,
            Self::HQ51 => 0x05,
            Self::HQ31 => 0x06,
            Self::HQ62 => 0x07,
            Self::HQ42 => 0x08,
            Self::HQ52 => 0x09,
            Self::HQ8 => 0x0A,
        }
    }

    pub fn bits(&self) -> u8 {
        match self {
            Self::FP16 => 16,
            Self::HQ3K => 3,
            Self::HQ31 => 3,
            Self::HQ41 => 4,
            Self::HQ51 => 5,
            Self::HQ62 => 6,
            Self::HQ42 => 4,
            Self::HQ52 => 5,
            Self::HQ8 => 8,
        }
    }

    pub fn block_size(&self) -> usize {
        match self {
            Self::FP16 => 2,  // 2 bytes per element
            Self::HQ3K => HQ3K_BLOCK_SIZE,
            Self::HQ31 => HQ31_BLOCK_SIZE,
            Self::HQ41 => HQ41_BLOCK_SIZE,
            Self::HQ51 => HQ51_BLOCK_SIZE,
            Self::HQ62 => HQ62_BLOCK_SIZE,
            Self::HQ42 => HQ42_BLOCK_SIZE,
            Self::HQ52 => HQ52_BLOCK_SIZE,
            Self::HQ8 => HQ8_BLOCK_SIZE,
        }
    }

    /// Calcula bytes necesarios para N elementos
    pub fn size_for(&self, numel: usize) -> usize {
        match self {
            Self::FP16 => numel * 2,
            Self::HQ3K => {
                let num_blocks = (numel + SUPER_BLOCK_SIZE - 1) / SUPER_BLOCK_SIZE;
                num_blocks * HQ3K_BLOCK_SIZE
            }
            Self::HQ31 => hq31_size(numel),
            Self::HQ41 => hq41_size(numel),
            Self::HQ51 => hq51_size(numel),
            Self::HQ62 => hq62_size(numel),
            Self::HQ42 => hq42_size(numel),
            Self::HQ52 => hq52_size(numel),
            Self::HQ8 => hq8_size(numel),
        }
    }
}

impl std::fmt::Display for QuantFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FP16 => write!(f, "FP16"),
            Self::HQ3K => write!(f, "HQ3K"),
            Self::HQ31 => write!(f, "HQ31"),
            Self::HQ41 => write!(f, "HQ41"),
            Self::HQ51 => write!(f, "HQ51"),
            Self::HQ62 => write!(f, "HQ62"),
            Self::HQ42 => write!(f, "HQ42"),
            Self::HQ52 => write!(f, "HQ52"),
            Self::HQ8 => write!(f, "HQ8"),
        }
    }
}

/// Cuantiza datos según el formato especificado
pub fn quantize(data: &[f32], format: QuantFormat, use_mse: bool) -> Vec<u8> {
    match format {
        QuantFormat::FP16 => {
            // Convertir a f16
            data.iter()
                .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
                .collect()
        }
        QuantFormat::HQ3K => {
            // TODO: Implementar HQ3K
            unimplemented!("HQ3K not yet implemented")
        }
        QuantFormat::HQ31 => quantize_hq31(data, use_mse),
        QuantFormat::HQ41 => quantize_hq41(data, use_mse),
        QuantFormat::HQ51 => quantize_hq51(data, use_mse),
        QuantFormat::HQ62 => quantize_hq62(data, use_mse),
        QuantFormat::HQ42 => quantize_hq42(data),
        QuantFormat::HQ52 => quantize_hq52(data),
        QuantFormat::HQ8 => quantize_hq8(data),
    }
}

/// Dequantiza datos según el formato
pub fn dequantize(data: &[u8], format: QuantFormat, numel: usize) -> Vec<f32> {
    match format {
        QuantFormat::FP16 => {
            data.chunks_exact(2)
                .map(|chunk| {
                    let bytes: [u8; 2] = [chunk[0], chunk[1]];
                    half::f16::from_le_bytes(bytes).to_f32()
                })
                .take(numel)
                .collect()
        }
        QuantFormat::HQ3K => {
            unimplemented!("HQ3K dequantize not yet implemented")
        }
        QuantFormat::HQ31 => dequantize_hq31(data, numel),
        QuantFormat::HQ62 => dequantize_hq62(data, numel),
        QuantFormat::HQ42 => dequantize_hq42(data, numel),
        QuantFormat::HQ52 => dequantize_hq52(data, numel),
        QuantFormat::HQ8 => dequantize_hq8(data, numel),
        QuantFormat::HQ41 | QuantFormat::HQ51 => {
            unimplemented!("compact dequantize pendiente (usar kernels del engine)")
        }
    }
}

// Formatos de HQS v4: códec x.3 de GPT (atención y embedding) y el bloque afín v4 (MLP).
pub mod vx3;
pub mod v4;
