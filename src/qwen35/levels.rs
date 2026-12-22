//! El escalón de cada grupo de matrices de la familia Qwen3.5 / Qwen4 (`--escalones`).
use anyhow::{bail, ensure, Context, Result};

/// El escalón de cada grupo de matrices. Los nombres son los dtype del HNF.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Levels {
    pub emb: &'static str, pub head: &'static str, pub attn: &'static str,
    pub lin: &'static str, pub mlp: &'static str, pub experts: &'static str,
    /// `mlp.down` aparte del resto de la MLP (grupo `mlp_down`); `None`: el de la MLP.
    pub mlp_down: Option<&'static str>,
    /// El `down` de los expertos en todas las capas (grupo `experts_down`); pisa a los tramos.
    pub experts_down: Option<&'static str>,
    /// Tramos de capas `(desde, hasta, escalón)`, ambas incluidas (grupo `experts@A-B`): gate_up y
    /// down de los expertos de esas capas. Si dos tramos se pisan, manda el último.
    pub experts_layers: Vec<(usize, usize, &'static str)>,
    /// La tabla de n-gramas del Qwen4: fp16, o por bloques de 32 (q8 o iq4nl).
    pub ple: &'static str,
    /// `down` y `up` de los mezcladores del Qwen4 (`hc_*`): fp16 o hq8.
    pub mixers: &'static str,
}

/// Lo que lee el MoE del motor.
fn expert_level_ok(level: &str) -> bool {
    level == "fp16" || level == crate::hqs::v4::DTYPE || level == crate::hqs::g16::DTYPE
}

impl Levels {
    pub fn fp16() -> Self {
        Levels { emb: "fp16", head: "fp16", attn: "fp16", lin: "fp16", mlp: "fp16", experts: "fp16", mlp_down: None,
            experts_down: None, experts_layers: Vec::new(), ple: "fp16", mixers: "fp16" }
    }

    /// `grupo=escalón` separados por comas, sobre una base en FP16. Grupos: `emb`, `head`,
    /// `attn`, `lin`, `mlp`, `mlp_down` (solo `mlp.down`, pisa a `mlp`), `experts`,
    /// `experts_down` (el down de los expertos en todas las capas), `experts@A-B` (gate_up y down
    /// de los expertos en las capas A a B), `ple` y `todo`.
    /// Escalones: `fp16`, `hq8`, `hq52`, `hq44`, `hq43_g32` y `hq33_g32` (4,25 y 3,25 bits, simétricos, sin
    /// importancia) y `hq31_g16` (3 bits, para tarjetas de 6 GB). Los expertos admiten `fp16`, `hq44`
    /// o `hq31_g16`, que es lo que lee el MoE del motor (`hq31_g16` desde el 2026-12-12); gate_up y
    /// down se leen cada uno con su formato, y puede cambiar de una capa a otra.
    /// La tabla de n-gramas (`ple`, Qwen4) va aparte: `fp16`, `q8` o `iq4nl`, por bloques de
    /// 32 para que cada fila se lea sola; `todo` no la toca. Tampoco toca los mezcladores del Qwen4
    /// (`mixers`, el `down` y el `up` de sus hyper-connections): `fp16` o `hq8`.
    pub fn parse(spec: &str) -> Result<Self> {
        let mut levels = Levels::fp16();
        for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (group, level) = part.split_once('=').with_context(|| format!("«{part}»: se espera grupo=escalón"))?;
            if group == "ple" {
                levels.ple = match level {
                    "fp16" => "fp16", "q8" | "q8_b32" => crate::hqs::b32::Q8_B32,
                    "iq4nl" | "iq4nl_b32" => crate::hqs::b32::IQ4NL_B32,
                    other => bail!("la tabla de n-gramas va en fp16, q8 o iq4nl, no en {other}"),
                };
                continue;
            }
            if group == "mixers" {
                levels.mixers = match level {
                    "fp16" => "fp16", "hq8" => "hq8",
                    other => bail!("los mezcladores van en fp16 o hq8, no en {other}"),
                };
                continue;
            }
            let level = match level {
                "fp16" => "fp16", "hq8" | "hq8k" => "hq8", "hq52" | "hq52k" => "hq52",
                "hq44" | "hq44k" => crate::hqs::v4::DTYPE,
                "hq31_g16" => crate::hqs::g16::DTYPE,
                "hq43_g32" => "hq43_g32", "hq33_g32" => "hq33_g32",
                other => bail!("escalón desconocido: {other} (fp16, hq8, hq52, hq44, hq43_g32, hq33_g32 o hq31_g16)"),
            };
            if let Some(range) = group.strip_prefix("experts@") {
                let (from, to) = range.split_once('-').unwrap_or((range, range));
                let (from, to): (usize, usize) = (from.parse().with_context(|| format!("«{part}»: capa inicial"))?,
                    to.parse().with_context(|| format!("«{part}»: capa final"))?);
                ensure!(from <= to, "«{part}»: el tramo va de menor a mayor");
                levels.experts_layers.push((from, to, level));
                continue;
            }
            match group {
                "emb" => levels.emb = level, "head" => levels.head = level, "attn" => levels.attn = level,
                "lin" => levels.lin = level, "mlp" => levels.mlp = level, "experts" => levels.experts = level,
                "mlp_down" => levels.mlp_down = Some(level),
                "experts_down" => levels.experts_down = Some(level),
                "todo" => {
                    levels = Levels { emb: level, head: level, attn: level, lin: level, mlp: level, ..levels };
                }
                other => bail!("grupo desconocido: {other} (emb, head, attn, lin, mlp, mlp_down, experts, experts_down, \
                    experts@A-B, ple, mixers o todo)"),
            }
        }
        let expert_levels = std::iter::once(levels.experts).chain(levels.experts_down)
            .chain(levels.experts_layers.iter().map(|r| r.2));
        for level in expert_levels {
            ensure!(expert_level_ok(level), "los expertos van en fp16, hq44 o hq31_g16: el MoE del motor no lee {level}");
        }
        Ok(levels)
    }

    pub fn describe(&self) -> String {
        let down = self.mlp_down.map(|d| format!(",mlp_down={d}")).unwrap_or_default();
        let mut experts = self.experts.to_string();
        for (from, to, level) in &self.experts_layers {
            experts += &format!(",experts@{from}-{to}={level}");
        }
        if let Some(d) = self.experts_down {
            experts += &format!(",experts_down={d}");
        }
        let mixers = if self.mixers == "fp16" { String::new() } else { format!(",mixers={}", self.mixers) };
        format!("emb={},head={},attn={},lin={},mlp={}{down},experts={experts},ple={}{mixers}", self.emb, self.head, self.attn,
            self.lin, self.mlp, self.ple)
    }

    /// El escalón de los expertos de la capa `layer` (gate_up si `down` es falso).
    fn expert_level(&self, layer: Option<usize>, down: bool) -> &'static str {
        if down {
            if let Some(d) = self.experts_down { return d; }
        }
        layer.and_then(|l| self.experts_layers.iter().rev().find(|r| r.0 <= l && l <= r.1).map(|r| r.2))
            .unwrap_or(self.experts)
    }

    /// El escalón de un tensor por su nombre canónico (sin el prefijo `text.`).
    pub(crate) fn of(&self, canonical: &str, shape: &[usize]) -> Result<&'static str> {
        let part = canonical.rsplit_once('.').map_or(canonical, |(head, _)| head);
        let split = part.split_once('.').filter(|(first, _)| first.starts_with("layer"));
        let layer = split.and_then(|(first, _)| first["layer".len()..].parse::<usize>().ok());
        let part = split.map_or(part, |(_, rest)| rest);
        let level = match part {
            "token_embedding" => self.emb,
            "lm_head" => self.head,
            "attn.q_proj" | "attn.k_proj" | "attn.v_proj" | "attn.o_proj" => self.attn,
            "lin.qkv" | "lin.z" | "lin.out" => self.lin,
            "mlp.down" => self.mlp_down.unwrap_or(self.mlp),
            "mlp.gate" | "mlp.up" => self.mlp,
            "hc_attn.down" | "hc_attn.up" | "hc_mlp.down" | "hc_mlp.up" | "hc_out.down" | "hc_out.up" => self.mixers,
            "moe.experts.gate_up" => self.expert_level(layer, false),
            "moe.experts.down" => self.expert_level(layer, true),
            "ple.ngram_table" => {
                ensure!(self.ple == "fp16" || (shape.len() == 2 && shape[1] % crate::hqs::b32::BLOCK == 0),
                    "{canonical}: {} pide filas de un múltiplo de 32 y tiene {:?}", self.ple, shape);
                return Ok(self.ple);
            }
            _ => "fp16",
        };
        ensure!(level == "fp16" || (shape.len() >= 2 && shape.last().map_or(false, |&c| c % 256 == 0)),
            "{canonical}: {level} pide filas de un múltiplo de 256 columnas y tiene {:?}", shape);
        Ok(level)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_group_takes_its_own_level_and_small_tensors_stay_in_fp16() {
        let levels = Levels::parse("todo=hq8,mlp=hq44,experts=hq44,head=hq52").unwrap();
        let of = |name: &str, shape: &[usize]| levels.of(name, shape).unwrap();
        assert_eq!(of("token_embedding.weight", &[1000, 1024]), "hq8");
        assert_eq!(of("lm_head.weight", &[1000, 1024]), "hq52");
        assert_eq!(of("layer3.attn.q_proj.weight", &[4096, 1024]), "hq8");
        assert_eq!(of("layer0.lin.qkv.weight", &[6144, 1024]), "hq8");
        assert_eq!(of("layer0.mlp.down.weight", &[1024, 3584]), crate::hqs::v4::DTYPE);
        assert_eq!(of("layer0.moe.experts.down.weight", &[256, 2048, 512]), crate::hqs::v4::DTYPE);
        for name in ["layer0.lin.a.weight", "layer0.lin.b.weight", "layer0.lin.conv.weight", "layer0.lin.a_log",
            "layer0.lin.norm.weight", "layer0.moe.router.weight", "layer0.moe.shared_gate.weight", "final_norm.weight"] {
            assert_eq!(of(name, &[16, 1024]), "fp16", "{name}");
        }
        assert_eq!(Levels::parse("").unwrap(), Levels::fp16());
        // «todo» no arrastra a los expertos: solo admiten fp16, hq44 o hq31_g16.
        assert_eq!(Levels::parse("todo=hq8").unwrap().experts, "fp16");
        assert!(Levels::parse("experts=hq8").is_err() && Levels::parse("experts=hq52").is_err());
        assert_eq!(Levels::parse("experts=hq31_g16").unwrap().experts, crate::hqs::g16::DTYPE);
        assert!(Levels::parse("mlp=q4").is_err() && Levels::parse("cosa=hq8").is_err());
        assert!(levels.of("layer0.mlp.down.weight", &[1024, 1000]).is_err());
    }

    #[test]
    fn mixers_have_their_own_level_and_todo_leaves_them_alone() {
        let shape = [256, 8192];
        let levels = Levels::parse("todo=hq8,mixers=hq8").unwrap();
        for name in ["layer0.hc_attn.down.weight", "layer39.hc_mlp.up.weight", "hc_out.down.weight", "hc_out.up.weight"] {
            assert_eq!(levels.of(name, &shape).unwrap(), "hq8", "{name}");
            assert_eq!(Levels::parse("todo=hq8").unwrap().of(name, &shape).unwrap(), "fp16", "{name}");
        }
        for name in ["layer0.hc_attn.norm.weight", "layer0.hc_mlp.inject.weight", "hc_out.norm.weight"] {
            assert_eq!(levels.of(name, &shape).unwrap(), "fp16", "{name}");
        }
        assert!(levels.describe().ends_with(",mixers=hq8") && !Levels::fp16().describe().contains("mixers"));
        assert!(Levels::parse("mixers=hq44").is_err());
    }

    #[test]
    fn experts_can_mix_levels_by_layer_and_between_gate_up_and_down() {
        let (g16, v4) = (crate::hqs::g16::DTYPE, crate::hqs::v4::DTYPE);
        let levels = Levels::parse("experts=hq31_g16,experts@24-39=hq44,experts_down=hq44").unwrap();
        let of = |name: &str| levels.of(name, &[256, 1024, 2048]).unwrap();
        assert_eq!(of("layer0.moe.experts.gate_up.weight"), g16);
        assert_eq!(of("layer23.moe.experts.gate_up.weight"), g16);
        assert_eq!(of("layer24.moe.experts.gate_up.weight"), v4);
        assert_eq!(of("layer39.moe.experts.gate_up.weight"), v4);
        assert_eq!(of("layer0.moe.experts.down.weight"), v4);
        assert_eq!(of("layer30.moe.experts.down.weight"), v4);
        // Sin experts_down, el down sigue al tramo de su capa.
        let tramo = Levels::parse("experts=hq31_g16,experts@5=hq44").unwrap();
        assert_eq!(tramo.of("layer5.moe.experts.down.weight", &[256, 2048, 512]).unwrap(), v4);
        assert_eq!(tramo.of("layer6.moe.experts.down.weight", &[256, 2048, 512]).unwrap(), g16);
        assert_eq!(levels.describe(),
            format!("emb=fp16,head=fp16,attn=fp16,lin=fp16,mlp=fp16,experts={g16},experts@24-39={v4},experts_down={v4},ple=fp16"));
        assert!(Levels::parse("experts@3-1=hq44").is_err());
        assert!(Levels::parse("experts@0-9=hq8").is_err() && Levels::parse("experts_down=hq52").is_err());
        assert!(Levels::parse("experts@x=hq44").is_err());
    }
}
