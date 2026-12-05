// src/hqs/b32.rs
// ============================================================================
// Formatos por bloques de 32: para tablas que se leen fila a fila
// ============================================================================
//
// Los formatos HQS van por superbloques de 256. Una tabla de la que por token solo se leen unas
// pocas filas cortas (la de n-gramas del Qwen4: filas de 128) necesita que cada fila se pueda
// descuantizar sola, y 128 no llena un superbloque. Aquí van dos formatos de bloques de 32
// pesos, los mismos que usan los GGUF para esa tabla:
//
// | dtype | bloque de 32 | bits/peso | como |
// |---|---|---:|---|
// | `q8_b32` | d (FP16), 32 códigos i8 | 8,5 | Q8_0: d = max|x| / 127 |
// | `iq4nl_b32` | d (FP16), 16 bytes de nibbles | 4,5 | IQ4_NL: índices a 16 valores no lineales |
//
// En IQ4_NL el valor es d · K[nibble] con K = IQ4NL_VALUES, el nibble bajo del byte j es el
// peso j y el alto el peso j + 16. La escala se busca como en llama.cpp
// (quantize_row_iq4_nl_impl, sin matriz de importancia): peso x² por valor y quince escalas
// de prueba alrededor de la que lleva el mayor valor a K[0].

use half::f16;
use rayon::prelude::*;

pub const BLOCK: usize = 32;
pub const Q8_B32_BYTES: usize = 34;
pub const IQ4NL_B32_BYTES: usize = 18;
pub const Q8_B32: &str = "q8_b32";
pub const IQ4NL_B32: &str = "iq4nl_b32";
pub const IQ4NL_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// Bytes de `elements` pesos (múltiplo de 32) en uno de estos formatos.
pub fn size(dtype: &str, elements: usize) -> Option<usize> {
    if elements % BLOCK != 0 { return None; }
    match dtype {
        Q8_B32 => Some(elements / BLOCK * Q8_B32_BYTES),
        IQ4NL_B32 => Some(elements / BLOCK * IQ4NL_B32_BYTES),
        _ => None,
    }
}

pub fn quantize(dtype: &str, values: &[f32]) -> Vec<u8> {
    assert!(values.len() % BLOCK == 0, "{dtype}: {} valores no son bloques de 32", values.len());
    match dtype {
        Q8_B32 => values.par_chunks(BLOCK).flat_map_iter(q8_block).collect(),
        IQ4NL_B32 => values.par_chunks(BLOCK).flat_map_iter(iq4nl_block).collect(),
        other => panic!("formato por bloques de 32 desconocido: {other}"),
    }
}

pub fn dequantize(dtype: &str, bytes: &[u8]) -> Vec<f32> {
    let width = if dtype == Q8_B32 { Q8_B32_BYTES } else { IQ4NL_B32_BYTES };
    assert!(bytes.len() % width == 0, "{dtype}: bytes que no son bloques enteros");
    let mut out = Vec::with_capacity(bytes.len() / width * BLOCK);
    for block in bytes.chunks_exact(width) {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        for j in 0..BLOCK {
            let q = if dtype == Q8_B32 {
                block[2 + j] as i8 as f32
            } else {
                let byte = block[2 + j % 16];
                IQ4NL_VALUES[usize::from(if j < 16 { byte & 15 } else { byte >> 4 })] as f32
            };
            out.push(d * q);
        }
    }
    out
}

fn q8_block(x: &[f32]) -> Vec<u8> {
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let d = amax / 127.0;
    let id = if d > 0.0 { 1.0 / d } else { 0.0 };
    let mut out = Vec::with_capacity(Q8_B32_BYTES);
    out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
    out.extend(x.iter().map(|v| (v * id).round().clamp(-127.0, 127.0) as i8 as u8));
    out
}

/// El valor de K más cercano (como best_index_int8 de llama.cpp).
fn nearest(x: f32) -> usize {
    let k = |i: usize| IQ4NL_VALUES[i] as f32;
    if x <= k(0) { return 0; }
    if x >= k(15) { return 15; }
    let (mut lo, mut hi) = (0usize, 15usize);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if x < k(mid) { hi = mid } else { lo = mid }
    }
    if x - k(hi - 1) < k(hi) - x { hi - 1 } else { hi }
}

fn iq4nl_block(x: &[f32]) -> Vec<u8> {
    const TRIES: i32 = 7;
    let k0 = IQ4NL_VALUES[0] as f32;
    let (mut amax, mut max) = (0.0f32, 0.0f32);
    for &v in x {
        if v.abs() > amax { amax = v.abs(); max = v; }
    }
    let mut out = vec![0u8; IQ4NL_B32_BYTES];
    if amax < 1e-15 { return out; }
    let weight: Vec<f32> = x.iter().map(|v| v * v).collect();
    // Suma de q·x y de q² con la escala inversa `id`.
    let fit = |id: f32| {
        let (mut sumqx, mut sumq2) = (0.0f32, 0.0f32);
        for (j, &v) in x.iter().enumerate() {
            let q = IQ4NL_VALUES[nearest(id * v)] as f32;
            sumqx += weight[j] * q * v;
            sumq2 += weight[j] * q * q;
        }
        (sumqx, sumq2)
    };
    let (sumqx, sumq2) = fit(-k0 / max);
    let mut d = sumqx / sumq2;
    let mut best = d * sumqx;
    for itry in -TRIES..=TRIES {
        let (sumqx, sumq2) = fit((itry as f32 + k0) / max);
        if sumq2 > 0.0 && sumqx * sumqx > best * sumq2 {
            d = sumqx / sumq2;
            best = d * sumqx;
        }
    }
    out[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    for j in 0..16 {
        let lo = nearest(id * x[j]) as u8;
        let hi = nearest(id * x[j + 16]) as u8;
        out[2 + j] = lo | (hi << 4);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize) -> Vec<f32> {
        (0..n).map(|i| {
            let t = i as f32;
            ((t * 0.37).sin() + 0.3 * (t * 1.91).cos()) * (1.0 + (i / 32 % 5) as f32)
        }).collect()
    }
    fn relative_error(a: &[f32], b: &[f32]) -> f32 {
        let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
        let den: f32 = a.iter().map(|x| x * x).sum();
        (num / den).sqrt()
    }

    #[test]
    fn sizes_are_those_of_the_gguf_formats() {
        assert_eq!(size(Q8_B32, 128), Some(4 * 34));
        assert_eq!(size(IQ4NL_B32, 128), Some(4 * 18));
        assert_eq!(size(IQ4NL_B32, 100), None);
        assert_eq!(quantize(IQ4NL_B32, &sample(256)).len(), 8 * 18);
    }

    #[test]
    fn round_trip_errors_are_those_of_q8_0_and_iq4_nl() {
        let x = sample(4096);
        let e8 = relative_error(&x, &dequantize(Q8_B32, &quantize(Q8_B32, &x)));
        let e4 = relative_error(&x, &dequantize(IQ4NL_B32, &quantize(IQ4NL_B32, &x)));
        assert!(e8 < 0.006, "q8_b32: {e8}");
        assert!(e4 < 0.08 && e4 > e8, "iq4nl_b32: {e4}");
    }

    #[test]
    fn iq4nl_searches_the_scale_and_packs_low_and_high_nibbles() {
        // Un bloque que es exactamente d · K en un orden conocido sale sin error.
        let d = 0.01f32;
        let x: Vec<f32> = (0..32).map(|j| d * IQ4NL_VALUES[(j * 7) % 16] as f32).collect();
        let bytes = quantize(IQ4NL_B32, &x);
        let back = dequantize(IQ4NL_B32, &bytes);
        assert!(relative_error(&x, &back) < 1e-3);
        assert_eq!(bytes[2] & 15, 0);            // peso 0: K[0]
        assert_eq!(bytes[2] >> 4, (16 * 7 % 16) as u8);   // peso 16
        assert!(quantize(IQ4NL_B32, &[0.0; 32]).iter().all(|&b| b == 0));
    }
}
