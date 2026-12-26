use super::*;
use half::f16;

impl VkContext {
    pub(super) fn startup_probes(&mut self) -> Result<()> {
        if !self.test_round()? {
            if self.software_half {
                return Err(backend("Software FP16 rounding probe failed"));
            }
            self.software_half = true;
            if !self.test_round()? {
                return Err(backend("FP16 round-to-nearest-even unavailable"));
            }
        }
        if self.gpu.coop_probe && !self.software_half {
            self.coop = true;
            for bits in [16, 8, 4] {
                match self.test_coop(bits) {
                    Ok(true) => {}
                    Err(e @ BciError::DeviceLost(_)) => return Err(e),
                    _ => {
                        self.coop = false;
                        break;
                    }
                }
            }
        }
        Ok(())
    }
    fn test_round(&mut self) -> Result<bool> {
        let mut v = Vec::new();
        for x in [
            1.0 + 1.0 / 2048.0,
            1.0 + 3.0 / 2048.0,
            1.0 + 3.0 / 4096.0,
            2.0 - 1.0 / 4096.0,
            2.0f32.powi(-25),
            3.0 * 2.0f32.powi(-25),
            2.0f32.powi(-24),
            2.0f32.powi(-14) - 2.0f32.powi(-25),
            65504.,
            65520.,
            0.,
        ] {
            v.extend([x, -x]);
        }
        v.extend([f32::INFINITY, f32::NAN]);
        self.round_matches(&v)
    }
    pub(super) fn round_matches(&mut self, values: &[f32]) -> Result<bool> {
        let input = self.gpu.upload(values)?;
        let output = self.gpu.host(2 * values.len() as u64)?;
        let op = u32::from(self.software_half);
        let mut batch = self.record()?;
        let n = values.len() as u32 / 2;
        batch.dispatch(
            k("round_test", op),
            bind![&input, &output],
            &[n],
            [n.div_ceil(32), 1, 1],
        )?;
        batch.submit()?;
        let words = output.read::<u32>(2 * values.len(), 0)?;
        Ok(values.iter().enumerate().all(|(i, &x)| {
            let at = 4 * (i / 2);
            let j = i % 2;
            let h = f16::from_f32(x);
            (words[at + 3] >> j) & 1 == u32::from(x.is_finite())
                && (x.is_nan()
                    || ((words[at] >> (16 * j)) as u16 == h.to_bits()
                        && words[at + 1 + j] == h.to_f32().to_bits()))
        }))
    }
    fn test_coop(&mut self, bits: u32) -> Result<bool> {
        // Dyadic values make all tile accumulation orders exactly comparable.
        let bits = bits as usize;
        let mut input = vec![0u16; 1024];
        let mut decoded = vec![0f32; 1024];
        let mut packed = vec![
            0u32;
            32 * bits
                + match bits {
                    8 => 16,
                    4 => 32,
                    _ => 0,
                }
        ];
        let half = |v| u32::from(f16::from_f32(v).to_bits());
        for i in 0..1024 {
            let (r, k, g) = (i / 64, i % 64, i / 32);
            input[i] = half(((r * 7 + k * 5) % 13) as f32 - 6.) as u16;
            let scale = if g % 2 == 0 { 0.5 } else { 0.25 };
            let code = match bits {
                16 => {
                    decoded[i] = ((r * 5 + k * 11) % 17) as f32 - 8.;
                    half(decoded[i])
                }
                8 => {
                    let signed = ((r * 53 + k * 17) % 256) as i32 - 128;
                    decoded[i] = signed as f32 * scale;
                    packed[256 + g / 2] |= half(scale) << (16 * (g % 2));
                    signed as u32 & 255
                }
                _ => {
                    let q = ((r * 5 + k * 11) % 16) as u32;
                    let bias = if g % 3 == 0 { 1. } else { -2. };
                    decoded[i] = q as f32 * scale + bias;
                    packed[128 + g] = half(scale) | (half(bias) << 16);
                    q
                }
            };
            packed[i * bits / 32] |= code << (i * bits % 32);
        }
        let x = self.gpu.upload(&input)?;
        let w = self.gpu.upload(&packed)?;
        let y = self.gpu.host(256u32)?;
        let mut b = self.record()?;
        b.dispatch(
            k("coopmat", 0).bits(bits as u32),
            bind![&w, &x, &y],
            &[64, 16],
            [1; 3],
        )?;
        b.submit()?;
        let out = y.read::<f32>(256, 0)?;
        Ok(out.iter().enumerate().all(|(i, &v)| {
            (0..64)
                .map(|a| {
                    f16::from_bits(input[(i / 16) * 64 + a]).to_f32() * decoded[(i % 16) * 64 + a]
                })
                .sum::<f32>()
                == v
        }))
    }
}
