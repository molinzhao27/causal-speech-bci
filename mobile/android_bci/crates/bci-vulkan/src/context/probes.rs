use super::*;
use half::f16;

impl VkContext {
    pub(super) fn startup_probes(&mut self, cfg: &RuntimeConfig) -> Result<()> {
        if !self.test_round()? {
            if self.software_half {
                return Err(backend("Software FP16 rounding probe failed"));
            }
            self.software_half = true;
            if !self.test_round()? {
                return Err(backend("FP16 round-to-nearest-even unavailable"));
            }
        }
        let requested = cfg.enable_fp16_activations
            || std::env::var_os("BCI_VULKAN_FP16_ACTIVATIONS").is_some_and(|v| v == "1");
        if requested && self.gpu.caps.has_storage16 && !self.software_half {
            match self.test_storage16() {
                Ok((storage, mul)) => {
                    self.features.fp16_activations = storage;
                    self.features.native_half_mul = storage && mul;
                }
                Err(e @ BciError::DeviceLost(_)) => return Err(e),
                Err(_) => {}
            }
        }
        if cfg.enable_coopmat && self.gpu.coop_probe && !self.software_half {
            for bits in [16, 8, 4] {
                match self.test_coop(bits) {
                    Ok(true) => {}
                    Err(e @ BciError::DeviceLost(_)) => return Err(e),
                    _ => return Ok(()),
                }
            }
            self.features.coopmat_enabled = true;
        }
        Ok(())
    }
    pub(super) fn test_storage16(&mut self) -> Result<(bool, bool)> {
        // Do not infer typed SSBO conversion from packHalf2x16. Include
        // even/odd ties, signed zero and the normal/subnormal boundary.
        let values = [
            0.,
            -0.,
            1. + 1. / 2048.,
            -(1. + 3. / 2048.),
            2f32.powi(-24),
            -2f32.powi(-25),
            3. * 2f32.powi(-25),
            2f32.powi(-14) - 2f32.powi(-25),
            -0.03125,
            0.000137,
            0.11,
            -0.13,
            0.91,
            -0.95,
            2.57,
            -3.17,
        ];
        let codes = [-128i8, 127, -3, 11];
        let n = values.len() as u32;
        let x = self.gpu.upload(&values)?;
        let half = self.gpu.allocate(2 * u64::from(n), Memory::Device)?;
        let y = self.gpu.host(2 * n)?;
        let mut b = self.record()?;
        for (name, src, dst) in [
            ("gemv_gemm_half_out", &x, &half),
            ("gemv_gemm_half_in", &half, &y),
        ] {
            b.dispatch(
                k(name, 5),
                bind![None, src, dst, None, None, None, src],
                &[n, u32::from_le_bytes(codes.map(|v| v as u8))],
                [1; 3],
            )?;
        }
        b.submit()?;
        let read = y.read::<u32>(values.len() * 2, 0)?;
        // Some translation layers widen half products even when actual
        // SSBO stores round correctly. Keep the existing W8 conversion there.
        let (mut storage, mut mul) = (true, true);
        for (i, &v) in values.iter().enumerate() {
            let rounded = f16::from_f32(v).to_f32();
            let product = f16::from_f32(rounded * f32::from(codes[i % 4])).to_f32();
            storage &= read[i] == rounded.to_bits();
            mul &= read[values.len() + i] == product.to_bits();
        }
        Ok((storage, mul))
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
    pub(super) fn test_coop(&mut self, bits: u32) -> Result<bool> {
        // Dyadic values make all tile accumulation orders exactly comparable.
        let bits = bits as usize;
        const N: usize = 17;
        const STRIDE: usize = 32;
        const BASE: usize = 8;
        const SPLITS: usize = 8;
        // One skipped input row, a partial token tile and sentinel columns
        // on both sides expose bad offsets, split strides and tail stores.
        let mut input = vec![0u16; (N + 1) * 64];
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
        for (i, v) in input.iter_mut().enumerate() {
            *v = half((((i / 64) * 7 + i % 64 * 5) % 13) as f32 - 6.) as u16;
        }
        for i in 0..1024 {
            let (r, k, g) = (i / 64, i % 64, i / 32);
            // The low half in each W8 pair is the speech per-row scale.
            let scale = if (g + r) % 2 == 0 { 0.5 } else { 0.25 };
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
        let bias = |r: usize| (r as f32 - 8.) / 16.;
        for r in (0..16).step_by(2) {
            packed.push(half(bias(r)) | (half(bias(r + 1)) << 16));
        }
        let x = self.gpu.upload(&input)?;
        let floats = input
            .iter()
            .map(|&v| f16::from_bits(v).to_f32())
            .collect::<Vec<_>>();
        let speech = self.gpu.upload(&floats)?;
        let w = self.gpu.upload(&packed)?;
        let init = -3.25f32;
        let y = self.gpu.upload(&vec![init; SPLITS * N * STRIDE])?;
        let residual = self.gpu.upload(&[init; N * STRIDE])?;
        let mut b = self.record()?;
        b.dispatch(
            k("coopmat", 0).bits(bits as u32),
            bind![&w, &x, &y],
            &[
                64,
                16,
                N as u32,
                BASE as u32,
                STRIDE as u32,
                1,
                SPLITS as u32,
                0,
            ],
            [1, 2, SPLITS as u32],
        )?;
        b.dispatch(
            k("coopmat", 1).bits(bits as u32).fusion(1),
            bind![&w, &speech, &residual],
            &[64, 16, N as u32, 64, BASE as u32, STRIDE as u32, 0, 16, 0],
            [1, 2, 1],
        )?;
        b.submit()?;
        let out = y.read::<f32>(SPLITS * N * STRIDE, 0)?;
        let updated = residual.read::<f32>(N * STRIDE, 0)?;
        for (i, &v) in updated.iter().enumerate() {
            let t = i / STRIDE;
            let r = (i % STRIDE).wrapping_sub(BASE);
            let mut expected = init;
            if r < 16 {
                expected += bias(r);
            }
            for z in 0..SPLITS {
                let mut partial = init;
                if r < 16 {
                    partial = 0.;
                    for k in 32 * z..(32 * z + 32).min(64) {
                        let activation = floats[(t + 1) * 64 + k];
                        let weight = decoded[r * 64 + k];
                        partial += activation * weight;
                        // Speech uses the first W8 scale for both 32-wide groups.
                        let scale = if bits != 8 || k < 32 {
                            1.
                        } else if r % 2 == 0 {
                            2.
                        } else {
                            0.5
                        };
                        expected += activation * weight * scale;
                    }
                }
                if out[z * N * STRIDE + i] != partial {
                    return Ok(false);
                }
            }
            if v != expected {
                return Ok(false);
            }
        }
        Ok(true)
    }
}
