//! HQ31 con grupos de 16 (`hq31_g16`): 3 bits por peso y 3,75 con los metadatos.
//!
//! El HQ31 (`compact.rs`) lleva escala y mínimo cada 8 pesos y gasta así 1 bit por peso en
//! metadatos (4,25 bits). Con grupos de 16 se queda en 120 bytes por superbloque de 256:
//!
//! | bytes | qué |
//! |---|---|
//! | 0-5 | `d_scale`, `d_min`, `min_base` (FP16) |
//! | 6-7 | relleno (ceros) |
//! | 8-15 | escala de cada grupo en 4 bits; el grupo par en el nibble alto, como el HQ31 |
//! | 16-23 | mínimo de cada grupo en 4 bits, igual |
//! | 24-119 | los 256 valores de 3 bits: 3 bytes por cada 8, el primero en los bits bajos |
//!
//! Peso = q · (`d_scale` · s/15) / 7 + `min_base` + `d_min` · m/15, con q en 0-7 y s, m en 0-15.
//! Cada grupo prueba todas las escalas útiles con todos los mínimos y se queda con la de menor
//! error: en el DiT de Qwen-Image-2512 da un 12,7 % de error L2 frente al 9,7 % del HQ31, con
//! medio bit menos (docs/HNFV10.md §22).
use half::f16;
use rayon::prelude::*;

pub const DTYPE: &str = "hq31_g16";
pub const BLOCK: usize = 120;
const SUPER: usize = 256;
const GROUP: usize = 16;
const GROUPS: usize = SUPER / GROUP;
const HEADER: usize = 24;

pub fn size(elements: usize) -> usize {
    elements.div_ceil(SUPER) * BLOCK
}

/// El FP16 más cercano que no queda por debajo (`up`) o por encima (`!up`) de `x`.
fn f16_toward(x: f32, up: bool) -> f16 {
    let h = f16::from_f32(x);
    let v = h.to_f32();
    if (up && v >= x) || (!up && v <= x) { return h; }
    let bits = h.to_bits();
    // Un paso de FP16 en la dirección pedida: hacia arriba sube la magnitud de los positivos y
    // baja la de los negativos.
    let away = (h.is_sign_positive() && up) || (h.is_sign_negative() && !up);
    let next = if bits & 0x7fff == 0 { if up { 0x0001 } else { 0x8001 } } else if away { bits + 1 } else { bits - 1 };
    f16::from_bits(next)
}

/// Lo que guarda un grupo: escala, mínimo y los 16 valores. `w` pesa el error de cada valor.
fn best_group(x: &[f32], w: &[f32], d_scale: f32, d_min: f32, min_base: f32) -> (u8, u8, [u8; GROUP]) {
    let (lo, hi) = x.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    let range = hi - lo;
    // Con 7 pasos, una escala que no llega a media amplitud no gana nunca: se salta.
    let s_lo = if d_scale > 0.0 { ((7.5 * range / d_scale).floor() as u8).clamp(1, 15) } else { 0 };
    let mut best = (f32::MAX, 0u8, 0u8);
    for s in s_lo..=15 {
        let scale = d_scale * (s as f32 / 15.0);
        let step = scale / 7.0;
        // El mejor mínimo cae entre lo y hi − 7 pasos (con medio paso de holgura): solo esos.
        let code = |v: f32| if d_min > 0.0 { (v - min_base) / d_min * 15.0 } else { 0.0 };
        let m_lo = (code(lo - step / 2.0).floor() - 1.0).clamp(0.0, 15.0) as u8;
        let m_hi = (code(lo.max(hi - 7.0 * step) + step / 2.0).ceil() + 1.0).clamp(0.0, 15.0) as u8;
        for m in m_lo..=m_hi {
            let min_f = min_base + d_min * (m as f32 / 15.0);
            let mut err = 0f32;
            for (&v, &wv) in x.iter().zip(w) {
                let q = if step > 0.0 { ((v - min_f) / step).round().clamp(0.0, 7.0) } else { 0.0 };
                let d = q * step + min_f - v;
                err += wv * d * d;
            }
            if err < best.0 { best = (err, s, m); }
        }
    }
    let (_, s, m) = best;
    let step = d_scale * (s as f32 / 15.0) / 7.0;
    let min_f = min_base + d_min * (m as f32 / 15.0);
    let mut q = [0u8; GROUP];
    for (i, &v) in x.iter().enumerate() {
        q[i] = if step > 0.0 { ((v - min_f) / step).round().clamp(0.0, 7.0) as u8 } else { 0 };
    }
    (s, m, q)
}

fn superblock(x: &[f32; SUPER], w: &[f32; SUPER]) -> [u8; BLOCK] {
    let mut lo = [0f32; GROUPS];
    let mut range = [0f32; GROUPS];
    for g in 0..GROUPS {
        let c = &x[g * GROUP..(g + 1) * GROUP];
        let (a, b) = c.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        lo[g] = a;
        range[g] = b - a;
    }
    // Hacia el lado seguro: la escala y el mínimo más altos alcanzan a todos los grupos.
    let min_base = f16_toward(lo.iter().cloned().fold(f32::MAX, f32::min), false);
    let d_min = f16_toward(lo.iter().cloned().fold(f32::MIN, f32::max) - min_base.to_f32(), true);
    let d_scale = f16_toward(range.iter().cloned().fold(0.0, f32::max), true);
    let mut out = [0u8; BLOCK];
    out[0..2].copy_from_slice(&d_scale.to_le_bytes());
    out[2..4].copy_from_slice(&d_min.to_le_bytes());
    out[4..6].copy_from_slice(&min_base.to_le_bytes());
    let mut codes = [0u8; SUPER];
    for g in 0..GROUPS {
        let (s, m, q) = best_group(&x[g * GROUP..(g + 1) * GROUP], &w[g * GROUP..(g + 1) * GROUP], d_scale.to_f32(),
            d_min.to_f32(), min_base.to_f32());
        let shift = if g % 2 == 0 { 4 } else { 0 };
        out[8 + g / 2] |= s << shift;
        out[16 + g / 2] |= m << shift;
        codes[g * GROUP..(g + 1) * GROUP].copy_from_slice(&q);
    }
    for chunk in 0..SUPER / 8 {
        let mut bits = 0u32;
        for k in 0..8 { bits |= (codes[chunk * 8 + k] as u32) << (k * 3); }
        out[HEADER + chunk * 3..HEADER + chunk * 3 + 3].copy_from_slice(&bits.to_le_bytes()[..3]);
    }
    out
}

/// Cuantiza por superbloques de 256; el último se rellena con ceros.
pub fn quantize(data: &[f32]) -> Vec<u8> {
    let blocks: Vec<[u8; BLOCK]> = data.par_chunks(SUPER).map(|c| {
        let mut x = [0f32; SUPER];
        x[..c.len()].copy_from_slice(c);
        superblock(&x, &[1.0; SUPER])
    }).collect();
    blocks.concat()
}

/// Como `quantize`, con la importancia de cada columna (`cols` por fila, múltiplo de 256): el error
/// de cada peso cuenta importancia · √(2·media(x²) + x²), como en el HQ52 con importancia.
pub fn quantize_weighted(data: &[f32], cols: usize, imp: &[f32]) -> anyhow::Result<Vec<u8>> {
    anyhow::ensure!(cols > 0 && cols % SUPER == 0, "hq31_g16 con importancia pide filas de superbloques enteros");
    anyhow::ensure!(data.len() % cols == 0, "los valores no son un número entero de filas");
    anyhow::ensure!(imp.len() == cols, "la importancia tiene que traer un valor por columna");
    anyhow::ensure!(imp.iter().all(|v| v.is_finite() && *v >= 0.0), "importancia no finita o negativa");
    let blocks: Vec<[u8; BLOCK]> = data.par_chunks(SUPER).enumerate().map(|(i, c)| {
        let x: &[f32; SUPER] = c.try_into().unwrap();
        let col = (i * SUPER) % cols;
        let sigma2 = 2.0 * x.iter().map(|v| v * v).sum::<f32>() / SUPER as f32;
        let mut w = [0f32; SUPER];
        for k in 0..SUPER { w[k] = imp[col + k] * (sigma2 + x[k] * x[k]).sqrt(); }
        superblock(x, &w)
    }).collect();
    Ok(blocks.concat())
}

pub fn dequantize(data: &[u8], elements: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(data.len() / BLOCK * SUPER);
    for b in data.chunks_exact(BLOCK) {
        let d_scale = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let d_min = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let min_base = f16::from_le_bytes([b[4], b[5]]).to_f32();
        for g in 0..GROUPS {
            let shift = if g % 2 == 0 { 4 } else { 0 };
            let s = (b[8 + g / 2] >> shift) & 0x0f;
            let m = (b[16 + g / 2] >> shift) & 0x0f;
            let step = d_scale * (s as f32 / 15.0) / 7.0;
            let min_f = min_base + d_min * (m as f32 / 15.0);
            for i in 0..GROUP {
                let k = g * GROUP + i;
                let at = HEADER + (k / 8) * 3;
                let bits = b[at] as u32 | (b[at + 1] as u32) << 8 | (b[at + 2] as u32) << 16;
                let q = (bits >> ((k % 8) * 3)) & 0x07;
                out.push(q as f32 * step + min_f);
            }
        }
    }
    out.truncate(elements);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    fn l2(a: &[f32], b: &[f32]) -> f32 {
        let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
        (num / a.iter().map(|x| x * x).sum::<f32>()).sqrt()
    }

    #[test]
    fn size_and_layout() {
        assert_eq!(size(256), 120);
        assert_eq!(size(257), 240);
        assert_eq!(BLOCK, HEADER + SUPER * 3 / 8);
        // El contenedor tiene que conocer el tamaño, o el HNF no se cierra.
        assert_eq!(crate::metadata::Metadata::bytes_for(DTYPE, 512), Some(240));
        // Grupo 0 entero a 1 y el resto a 0: el mínimo del grupo 0 va en el nibble alto.
        let mut x = vec![0f32; 256];
        x[..16].iter_mut().for_each(|v| *v = 1.0);
        let q = quantize(&x);
        assert_eq!(q.len(), 120);
        assert_eq!(dequantize(&q, 256), x);
        assert_eq!(q[16] & 0x0f, 0, "el grupo 1 (impar) tiene el mínimo 0 en el nibble bajo");
        assert_eq!(q[16] >> 4, 15, "el grupo 0 (par) tiene el mínimo más alto en el nibble alto");
    }

    #[test]
    fn gaussian_weights_stay_close() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let x: Vec<f32> = (0..256 * 64).map(|_| {
            let (u, v): (f32, f32) = (rng.gen_range(1e-6..1.0), rng.gen_range(0.0..1.0));
            0.02 * (-2.0 * u.ln()).sqrt() * (6.283_185 * v).cos()
        }).collect();
        let back = dequantize(&quantize(&x), x.len());
        let e = l2(&x, &back);
        // 3 bits uniformes sobre una normal: algo más del 10 % (el HQ31 de grupos de 8, ~9 %).
        assert!(e < 0.14, "error {e}");
        let hq31 = crate::hqs::dequantize_hq31(&crate::hqs::quantize_hq31(&x, true), x.len());
        assert!(e > l2(&x, &hq31), "con grupos de 16 no puede quedar por debajo del HQ31");
    }

    #[test]
    fn importance_moves_error_to_unimportant_columns() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let x: Vec<f32> = (0..256 * 32).map(|_| rng.gen_range(-0.05f32..0.05)).collect();
        // Uniforme: igual que sin importancia.
        assert_eq!(quantize_weighted(&x, 256, &[1.0; 256]).unwrap().len(), quantize(&x).len());
        // Las columnas pares importan mil veces más: dentro de cada grupo, su error tiene que bajar.
        let imp: Vec<f32> = (0..256).map(|c| if c % 2 == 0 { 1000.0 } else { 1.0 }).collect();
        let (plain, weighted) = (dequantize(&quantize(&x), x.len()), dequantize(&quantize_weighted(&x, 256, &imp).unwrap(), x.len()));
        let half = |y: &[f32]| -> f32 { x.chunks(256).zip(y.chunks(256)).map(|(a, b)| (0..256).step_by(2).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>()).sum() };
        assert!(half(&weighted) < half(&plain), "la importancia no protege las columnas importantes");
    }

    #[test]
    fn half_precision_bounds_are_on_the_safe_side() {
        let x = 0.1234567f32;
        assert!(f16_toward(x, true).to_f32() >= x && f16_toward(x, false).to_f32() <= x);
        assert!(f16_toward(-x, true).to_f32() >= -x && f16_toward(-x, false).to_f32() <= -x);
        assert_eq!(f16_toward(0.5, true).to_f32(), 0.5);
    }
}
