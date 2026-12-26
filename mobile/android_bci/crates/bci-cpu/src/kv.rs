//! Per-head KV codecs and the pinned-prefix FIFO.
use crate::kernels::{half, read_half, Tensor};
use crate::{invalid, BciError, KvCacheMode, Result};
use half::f16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bank {
    Encoder,
    Cross,
    Decoder,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Storage {
    Float,
    Half,
    Q8,
    Blocks,
    Q11,
}

pub(crate) fn storage(mode: KvCacheMode, bank: Bank) -> Storage {
    use KvCacheMode as K;
    match (mode, bank) {
        (K::Q11_0, _) => Storage::Q11,
        (K::Q8CrossBlocks, Bank::Cross) => Storage::Blocks,
        (K::Q8_0, _)
        | (K::Q8Decoder, Bank::Decoder | Bank::Cross)
        | (K::Q8Source, Bank::Encoder | Bank::Cross)
        | (K::Q8Cross, Bank::Cross) => Storage::Q8,
        _ => Storage::Half,
    }
}

impl Storage {
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn direct(self, width: usize) -> bool {
        width == 64
            && matches!(self, Self::Half | Self::Q8 | Self::Blocks)
            && crate::arm::attention::available()
    }
    fn head_bytes(self, width: usize) -> Result<usize> {
        match self {
            Self::Float => Ok(width * 4),
            Self::Half => Ok(width * 2),
            Self::Q8 => Ok(width + 2),
            Self::Blocks if width == 64 => Ok(68),
            Self::Q11 if width == 64 => Ok(90),
            _ => Err(invalid("Grouped Q8 and Q11 KV require 64-wide heads")),
        }
    }

    fn encode(self, x: &[f32], dest: &mut [u8]) -> Result<()> {
        match self {
            Self::Float => {
                for (&v, p) in x.iter().zip(dest.chunks_mut(4)) {
                    p.copy_from_slice(&v.to_le_bytes());
                }
                return Ok(());
            }
            Self::Half => {
                #[cfg(target_arch = "aarch64")]
                let start = crate::arm::attention::store_half(x, dest);
                #[cfg(not(target_arch = "aarch64"))]
                let start = 0;
                for (&v, p) in x[start..].iter().zip(dest[2 * start..].chunks_mut(2)) {
                    p.copy_from_slice(&f16::from_f32(v).to_le_bytes());
                }
                return Ok(());
            }
            _ => {}
        }
        let group = if self == Self::Blocks { 32 } else { x.len() };
        let q11 = self == Self::Q11;
        let limit = if q11 { 1023.0 } else { 127.0 };
        for (g, values) in x.chunks_exact(group).enumerate() {
            #[cfg(target_arch = "aarch64")]
            let peak = crate::arm::attention::abs_peak(values);
            #[cfg(not(target_arch = "aarch64"))]
            let peak = values.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            if !peak.is_finite() {
                return Err(BciError::Backend("Nonfinite KV code".into()));
            }
            let scale = half(peak / limit);
            if !scale.is_finite() {
                return Err(BciError::Backend("KV scale exceeds binary16 range".into()));
            }
            let at = if q11 { 88 } else { x.len() + 2 * g };
            dest[at..at + 2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
            let mut high = 0u32;
            #[cfg(target_arch = "aarch64")]
            let n = if q11 {
                0
            } else {
                crate::arm::attention::store_q8(values, &mut dest[g * group..][..group], scale)
            };
            #[cfg(not(target_arch = "aarch64"))]
            let n = 0;
            for (i, &value) in values.iter().enumerate().skip(n) {
                if !value.is_finite() {
                    return Err(BciError::Backend("Nonfinite KV code".into()));
                }
                let z = if scale > 0.0 { value / scale } else { 0.0 };
                let q = z.round_ties_even().clamp(-limit, limit) as i32;
                if q11 {
                    let code = (q + 1024) as u32;
                    dest[i] = code as u8;
                    high |= (code >> 8) << (3 * (i % 8));
                    if i % 8 == 7 {
                        let off = 64 + i / 8 * 3;
                        dest[off..off + 3].copy_from_slice(&high.to_le_bytes()[..3]);
                        high = 0;
                    }
                } else {
                    dest[g * group + i] = q as u8;
                }
            }
        }
        Ok(())
    }

    fn decode(self, src: &[u8], dst: &mut [f32]) {
        match self {
            Self::Float => {
                for (v, p) in dst.iter_mut().zip(src.chunks(4)) {
                    *v = f32::from_le_bytes(p.try_into().unwrap());
                }
            }
            Self::Half => {
                #[cfg(target_arch = "aarch64")]
                let n = crate::arm::unpack_prefix(src, dst, 16, 1., 0.);
                #[cfg(not(target_arch = "aarch64"))]
                let n = 0;
                for (i, v) in dst.iter_mut().enumerate().skip(n) {
                    *v = read_half(src, 2 * i);
                }
            }
            Self::Q11 => {
                let scale = read_half(src, 88);
                for (g, values) in dst.chunks_mut(8).enumerate() {
                    let pos = 64 + g * 3;
                    let high = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], 0]);
                    for (j, v) in values.iter_mut().enumerate() {
                        let code = u32::from(src[g * 8 + j]) | (((high >> (3 * j)) & 7) << 8);
                        *v = half((code as i32 - 1024) as f32 * scale);
                    }
                }
            }
            Self::Q8 | Self::Blocks => {
                let width = dst.len();
                let group = if self == Self::Blocks { 32 } else { width };
                for (g, values) in dst.chunks_exact_mut(group).enumerate() {
                    let scale = read_half(src, width + 2 * g);
                    #[cfg(target_arch = "aarch64")]
                    let n = crate::arm::unpack_prefix(&src[g * group..], values, 8, scale, 0.);
                    #[cfg(not(target_arch = "aarch64"))]
                    let n = 0;
                    for (i, v) in values.iter_mut().enumerate().skip(n) {
                        *v = half((src[g * group + i] as i8 as f32) * scale);
                    }
                }
            }
        }
    }
}

pub(crate) struct KvBank {
    pub layers: usize,
    pub capacity: usize,
    pub sink: usize,
    width: usize,
    heads: usize,
    mode: Storage,
    row_bytes: usize,
    data: Vec<u8>,
}

impl KvBank {
    pub fn new(
        layers: usize,
        heads: usize,
        width: usize,
        capacity: usize,
        sink: usize,
        mode: Storage,
    ) -> Result<Self> {
        let row_bytes = 2 * heads * mode.head_bytes(width)?;
        if layers == 0 || heads == 0 || width == 0 || capacity <= sink {
            return Err(invalid("Invalid KV dimensions"));
        }
        let bytes = layers
            .checked_mul(capacity)
            .and_then(|v| v.checked_mul(row_bytes))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| invalid("Oversized KV dimensions"))?;
        Ok(Self {
            layers,
            capacity,
            sink,
            width,
            heads,
            mode,
            row_bytes,
            data: vec![0; bytes],
        })
    }

    pub fn seed(&mut self, values: &[f32]) -> Result<()> {
        assert_eq!(
            values.len(),
            self.layers * self.sink * 2 * self.width * self.heads
        );
        for (i, row) in values.chunks_exact(self.width * self.heads * 2).enumerate() {
            self.put(i / self.sink, i % self.sink, row)?;
        }
        Ok(())
    }

    fn index(&self, layer: usize, time: usize) -> usize {
        let slot = if time < self.capacity {
            time
        } else {
            self.sink + (time - self.sink) % (self.capacity - self.sink)
        };
        (layer * self.capacity + slot) * self.row_bytes
    }

    pub fn put(&mut self, layer: usize, time: usize, kv: &[f32]) -> Result<()> {
        assert_eq!(kv.len(), 2 * self.width * self.heads);
        let start = self.index(layer, time);
        let row = &mut self.data[start..start + self.row_bytes];
        let bytes = self.row_bytes / (2 * self.heads);
        for (x, out) in kv.chunks_exact(self.width).zip(row.chunks_exact_mut(bytes)) {
            self.mode.encode(x, out)?;
        }
        Ok(())
    }

    pub fn read(&self, layer: usize, time: usize, kv: &mut [f32]) {
        assert_eq!(kv.len(), 2 * self.width * self.heads);
        let start = self.index(layer, time);
        let row = &self.data[start..start + self.row_bytes];
        let bytes = self.row_bytes / (2 * self.heads);
        for (src, out) in row.chunks_exact(bytes).zip(kv.chunks_exact_mut(self.width)) {
            self.mode.decode(src, out);
        }
    }

    #[cfg(target_arch = "aarch64")]
    pub(crate) fn frame(&self, layer: usize, time: usize) -> &[u8] {
        let i = self.index(layer, time);
        &self.data[i..i + self.row_bytes]
    }

    pub(crate) fn attend(
        &self,
        qkv: &Tensor,
        layer: usize,
        end: usize,
        reserved: usize,
        offline: bool,
    ) -> Option<Tensor> {
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (qkv, layer, end, reserved, offline);
            None
        }
        #[cfg(target_arch = "aarch64")]
        {
            if !self.mode.direct(self.width) {
                return None;
            }
            let d = self.width * self.heads;
            let skip = reserved.saturating_sub(self.capacity);
            assert!(
                layer < self.layers
                    && end <= reserved
                    && end >= skip + self.sink
                    && end - skip >= qkv.rows
                    && qkv.cols == 3 * d
            );
            let first = end - skip - qkv.rows + 1;
            // Resolve wrap once, with the same reservation as visible_into.
            let frames: Vec<_> = (0..end - skip)
                .map(|i| self.frame(layer, if i < self.sink { i } else { i + skip }))
                .collect();
            let mut y = Tensor::new(qkv.rows, d);
            let grain = if frames.len() * y.data.len() < 16384 {
                y.data.len()
            } else {
                4 * d
            };
            crate::pool::chunks(&mut y.data, grain, |base, rows| {
                let at = |i: usize| frames[i];
                let tile = |i: usize| crate::arm::attention::Tile {
                    q: &qkv.data[i * qkv.cols..],
                    stride: qkv.cols,
                    visible: first + i,
                    causal: true,
                    offline,
                };
                for (b, group) in rows.chunks_mut(4 * d).enumerate() {
                    let t = base / d + b * 4;
                    let mut slices = group.chunks_exact_mut(d);
                    if slices.len() == 4 {
                        let mut out: [&mut [f32]; 4] =
                            std::array::from_fn(|_| slices.next().unwrap());
                        tile(t).packed::<4>(self.mode, at, &mut out);
                    } else {
                        for (i, row) in slices.enumerate() {
                            tile(t + i).packed::<1>(self.mode, at, &mut [row]);
                        }
                    }
                }
            });
            Some(y)
        }
    }

    pub fn visible_into(
        &self,
        out: &mut Tensor,
        layer: usize,
        end: usize,
        reserved: usize,
        cached: usize,
    ) {
        // Eviction uses the whole reserved quantum. Only arrived rows enter
        // attention. The pinned sink never moves, including after ring wrap.
        let skip = reserved.saturating_sub(self.capacity);
        assert!(layer < self.layers && reserved >= end && end >= self.sink + skip);
        let cols = 2 * self.heads * self.width;
        let mut keep = 0;
        if cached != 0 {
            assert!(
                cached <= end
                    && cached >= out.rows
                    && out.cols == cols
                    && out.rows >= self.sink
                    && cached - out.rows <= skip
            );
            let removed = (out.rows - self.sink).min(skip - (cached - out.rows));
            keep = out.rows - removed;
            if removed > 0 && keep > self.sink {
                out.data.copy_within(
                    (self.sink + removed) * cols..out.rows * cols,
                    self.sink * cols,
                );
            }
        }
        out.resize(end - skip, cols);
        for t in keep..out.rows {
            self.read(
                layer,
                if t < self.sink { t } else { t + skip },
                out.row_mut(t),
            );
        }
    }
}

/// Expanded cross-attention rows live across searches, including forced
/// suffix scoring. On a new arrival only surviving rows and new K/V are used.
#[derive(Default)]
pub(crate) struct Cross {
    pub layers: Vec<Tensor>,
    cached_end: usize,
}

impl Cross {
    pub fn from_bank(bank: &KvBank) -> Self {
        let mut result = Self::default();
        result.update(bank, bank.capacity, bank.capacity);
        result
    }
    pub fn update(&mut self, bank: &KvBank, end: usize, reserved: usize) {
        if self.cached_end == end && end != 0 {
            return;
        }
        self.layers.resize_with(bank.layers, Tensor::default);
        for (i, layer) in self.layers.iter_mut().enumerate() {
            bank.visible_into(layer, i, end, reserved, self.cached_end);
        }
        self.cached_end = end;
    }
    pub fn invalidate(&mut self) {
        self.cached_end = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use KvCacheMode as K;
    use Storage::{Blocks, Half, Q11, Q8};

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn packed_attention_matches_individual_queries_across_wrap_and_partial_reservations() {
        if !crate::arm::attention::available() {
            return;
        }
        let heads = 3;
        let d = 64 * heads;
        for mode in [Half, Q8, Blocks] {
            let mut bank = KvBank::new(2, heads, 64, 64, 3, mode).unwrap();
            let mut arrived = 0;
            for end in [43, 70, 119, 201] {
                let reserved = end + 3;
                for t in arrived..end {
                    let x: Vec<_> = (0..2 * d)
                        .map(|i| ((t * 113 + i * 17 + i * t * 7) % 1021) as f32 / 240.0 - 2.0)
                        .collect();
                    bank.put(1, t, &x).unwrap();
                }
                arrived = end;
                let mut dense = Tensor::default();
                bank.visible_into(&mut dense, 1, end, reserved, 0);
                for n in [1, 2, 3, 4, 5, 7, 8, 13, 16, 33] {
                    let mut qkv = Tensor::new(n, 3 * d);
                    let mut queries = Tensor::new(n, d);
                    let mut expected = Tensor::new(n, d);
                    let first = dense.rows - n + 1;
                    for t in 0..n {
                        for (j, v) in qkv.row_mut(t)[..d].iter_mut().enumerate() {
                            *v = ((j * 113 + t * 17 + t * j) % 257) as f32 / 64.0 - 2.;
                        }
                        queries.row_mut(t).copy_from_slice(&qkv.row(t)[..d]);
                        let q = Tensor::from_vec(1, d, queries.row(t).to_vec());
                        let y = crate::kernels::attention(&q, &dense, heads, false, first + t);
                        expected.row_mut(t).copy_from_slice(&y.data);
                    }
                    let got = bank.attend(&qkv, 1, end, reserved, false).unwrap();
                    let grouped = crate::kernels::attention(&queries, &dense, heads, false, first);
                    for (t, (actual, reference)) in got
                        .data
                        .chunks_exact(d)
                        .zip(expected.data.chunks_exact(d))
                        .enumerate()
                    {
                        assert_eq!(actual, reference, "{mode:?} t={t} end={end} n={n}");
                        assert_eq!(grouped.row(t), reference);
                    }
                    // Neither the reservations nor a later query or value can
                    // change the first query of a partially visible tile.
                    if n > 1 {
                        qkv.data[3 * d..].fill(17.);
                        // Preserve the original packed scale. Quantizing
                        // the expanded row again can select a different one.
                        let old = bank.frame(1, end - 1).to_vec();
                        let at = bank.index(1, end - 1);
                        bank.put(1, end - 1, &vec![123.; 2 * d]).unwrap();
                        assert_eq!(
                            bank.attend(&qkv, 1, end, reserved, false).unwrap().row(0),
                            expected.row(0)
                        );
                        bank.data[at..at + old.len()].copy_from_slice(&old);
                    }
                }
            }
        }
    }

    #[test]
    fn all_modes_bank_selection_and_half_rounded_roundtrip() {
        let tests = [
            (K::Fp16, [Half, Half, Half]),
            (K::Q8_0, [Q8, Q8, Q8]),
            (K::Q8Decoder, [Half, Q8, Q8]),
            (K::Q8Source, [Q8, Q8, Half]),
            (K::Q8Cross, [Half, Q8, Half]),
            (K::Q8CrossBlocks, [Half, Blocks, Half]),
            (K::Q11_0, [Q11, Q11, Q11]),
        ];
        let values: [f32; 64] =
            std::array::from_fn(|i| (i as f32 * 17.3).cos() * if i < 32 { 10.0 } else { 0.01 });
        for (mode, expected) in tests {
            for (kind, codec) in [Bank::Encoder, Bank::Cross, Bank::Decoder]
                .into_iter()
                .zip(expected)
            {
                assert_eq!(storage(mode, kind), codec);
                let mut data = vec![255; codec.head_bytes(64).unwrap()];
                codec.encode(&values, &mut data).unwrap();
                let mut decoded = [0.0; 64];
                codec.decode(&data, &mut decoded);
                for i in 0..64 {
                    let group = if codec == Blocks {
                        &values[i / 32 * 32..i / 32 * 32 + 32]
                    } else {
                        &values[..]
                    };
                    let limit = if codec == Q11 { 1023.0 } else { 127.0 };
                    let scale = half(group.iter().fold(0.0f32, |m, v| m.max(v.abs())) / limit);
                    let code = (values[i] / scale).round_ties_even().clamp(-limit, limit);
                    assert_eq!(
                        decoded[i],
                        if codec == Half {
                            half(values[i])
                        } else {
                            half(code * scale)
                        }
                    );
                }
                codec.encode(&[0.0; 64], &mut data).unwrap();
                codec.decode(&data, &mut decoded);
                assert_eq!(decoded, [0.0; 64]);
            }
        }
        assert!(Q11.head_bytes(32).is_err());
        assert!(Blocks.head_bytes(128).is_err());
    }

    #[test]
    fn q11_high_plane_and_q8_ties_are_even() {
        let mut values = [0.0; 64];
        values[..8].copy_from_slice(&[-1023.0, -768.0, -512.0, -256.0, 0.0, 256.0, 512.0, 1023.0]);
        let mut data = [0; 90];
        Q11.encode(&values, &mut data).unwrap();
        assert_eq!(&data[..8], &[1, 0, 0, 0, 0, 0, 0, 255]);
        assert_eq!(&data[64..67], &[0x88, 0xc6, 0xfa]);
        assert_eq!(&data[88..], &[0x00, 0x3c]);
        let mut q = [0; 7];
        Q8.encode(&[0.5, 1.5, 2.5, -1.5, 127.0], &mut q).unwrap();
        assert_eq!(q, [0, 2, 2, 254, 127, 0, 60]);
    }

    #[test]
    fn q8_writes_match_scalar_at_ties_underflow_and_odd_widths() {
        for (codec, width) in [(Q8, 64), (Blocks, 64), (Q8, 19), (Q8, 7)] {
            let group = if codec == Blocks { 32 } else { width };
            let mut data = vec![0; codec.head_bytes(width).unwrap()];
            let mut x = vec![0.; width];
            for (i, value) in x.iter_mut().enumerate() {
                let v = [-0.5, -1.5, 1.5, 2.5, -2.5, 126.5, -127., 127.][i % 8];
                *value = if i < group { v } else { v * 0.125 };
            }
            codec.encode(&x, &mut data).unwrap();
            for (i, &value) in x.iter().enumerate() {
                let scale = if i < group { 1. } else { 0.125 };
                assert_eq!(data[i], (value / scale).round_ties_even() as i8 as u8);
            }
            x.fill(1.0e-20);
            codec.encode(&x, &mut data).unwrap();
            assert!(data.iter().all(|&v| v == 0));
            for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
                for i in [0, width - 1] {
                    x[i] = invalid;
                    assert!(codec.encode(&x, &mut data).is_err());
                    x[i] = 0.;
                }
            }
        }
    }

    #[test]
    fn partial_reservation_and_incremental_cross_expansion() {
        let mut bank = KvBank::new(1, 1, 1, 36, 4, Storage::Float).unwrap();
        let mut cross = Cross::default();
        for t in 0..52 {
            bank.put(0, t, &[t as f32, -(t as f32)]).unwrap();
            if [19, 35, 51].contains(&t) {
                cross.update(&bank, t + 1, t + 1);
            }
        }
        // Repeated reads at this arrival must reuse the expanded copy.
        bank.put(0, 51, &[999.0; 2]).unwrap();
        cross.update(&bank, 52, 52);
        assert_eq!(cross.layers[0].row(35)[0], 51.0);
        bank.put(0, 51, &[51.0, -51.0]).unwrap();
        for t in 52..55 {
            bank.put(0, t, &[t as f32, -(t as f32)]).unwrap();
        }
        cross.update(&bank, 55, 68);
        let layer = &cross.layers[0];
        assert_eq!(layer.rows, 23);
        for (i, t) in (0..4).chain(36..55).enumerate() {
            assert_eq!(layer.row(i), [t as f32, -(t as f32)]);
        }
        let mut fresh = Tensor::default();
        bank.visible_into(&mut fresh, 0, 55, 68, 0);
        assert_eq!(fresh.data, layer.data);
    }
}
