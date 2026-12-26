//! Sliced Whisper search. GPU control words contain the stopping state,
//! ancestry banks and a small table of deduplicated indirect dispatch grids.
use crate::{context::*, tokenizer::WhisperTokenizer, weights::Tensor, *};
use std::sync::Arc;

const LIVE_ROW: u32 = 34;
const TURN_ROW: u32 = 50;
pub(crate) fn capture_width(width: u32) -> bool {
    matches!(width, 3 | 5 | 8)
}

pub(crate) struct Beam {
    pub cache: u32,
    pub width: u32,
    pub budget: u32,
    pub prefix: u32,
    first_grid: u32,
    pub control: Buffer,
    pub ancestry: Buffer,
}
impl Beam {
    pub fn new(
        gpu: &Arc<Device>,
        cache: u32,
        width: u32,
        prefix: u32,
        budget: u32,
    ) -> Result<Self> {
        if !(1..=16).contains(&width) {
            return Err(invalid("Invalid search beam width"));
        }
        // The last 32 words before the indirect table are eight terminal
        // lengths, eight ranks and sixteen live scores. IDs own [8, 24).
        let first_grid = 32 + cache + 32;
        let mut init = vec![0u32; (first_grid + 64 * 3) as usize];
        for i in 0..cache {
            init[32 + i as usize] = (((i + 1) as f64).powf(0.2) as f32).to_bits();
        }
        let control = gpu.upload(&init)?;
        let ancestry = gpu.host(2 * width * cache)?;
        let mut beam = Self {
            cache,
            width,
            budget,
            prefix,
            first_grid,
            control,
            ancestry,
        };
        beam.restart(budget, prefix)?;
        Ok(beam)
    }
    pub fn restart(&mut self, budget: u32, prefix: u32) -> Result<()> {
        if prefix == 0 || prefix >= self.cache || budget == 0 || budget > self.cache - prefix {
            return Err(invalid("Invalid search context or budget"));
        }
        self.prefix = prefix;
        self.budget = budget;
        let mut header = [0u32; 32];
        header[1] = 1;
        header[6] = f32::NEG_INFINITY.to_bits();
        header[26] = prefix;
        self.control.write(&header, 0)?;
        self.control
            .write(&[0u32], (self.first_grid - 16) as usize)?;
        self.ancestry.clear()
    }
    fn steps(&self) -> Result<u32> {
        let header = self.control.read::<u32>(3, 0)?;
        if header[0] != 1 || header[2] == 0 || header[2] > self.budget {
            return Err(backend("Invalid or nonfinite beam result"));
        }
        Ok(header[2])
    }
    pub fn run(
        &self,
        mut b: Batch<'_>,
        requested: u32,
        mut step: impl FnMut(&mut Batch<'_>, u32) -> Result<()>,
    ) -> Result<(f64, f64)> {
        let slice = if requested == 0 { 4 } else { requested.min(4) };
        let mut first = 0;
        loop {
            let end = (first + slice).min(self.budget);
            for j in first..end {
                // Prefill always runs. A stop clears remaining grids in this
                // slice immediately, including after a verified draft.
                if j == first.max(1) {
                    b.indirect(&self.control, self.first_grid, 28)?;
                }
                step(&mut b, j)?;
            }
            if let Some(times) = b.submit_slice(|| {
                let header = self.control.read::<u32>(3, 0)?;
                if header[0] != 0 {
                    return Ok(true);
                }
                if header[2] < end || header[2] >= self.budget {
                    return Err(backend("Invalid GPU beam progress"));
                }
                first = header[2];
                Ok(false)
            })? {
                return Ok(times);
            }
        }
    }
}

pub(crate) struct Live {
    pub beam: Beam,
    pub capacity: u32,
    vocab: u32,
    eos: u32,
    wait: u32,
    tiles_per_row: u32,
    mask: Buffer,
    raw: Buffer,
    tiles: Buffer,
    rows: Buffer,
    path: Buffer,
}
#[derive(Default)]
pub(crate) struct Classify<'a> {
    pub first: bool,
    pub final_arrival: bool,
    pub start: u32,
    pub targets: Option<&'a Buffer>,
}
impl Live {
    pub fn new(
        gpu: &Arc<Device>,
        beam: Beam,
        tokenizer: &WhisperTokenizer,
        mask: &Buffer,
        max_rows: u32,
    ) -> Result<Self> {
        let vocab = tokenizer.mask.len() as u32;
        let eos = tokenizer.eos;
        let wait = tokenizer.wait;
        let tiles_per_row = vocab.div_ceil(128);
        let width = beam.width;
        let capacity = max_rows.min(16).max(width);
        let tie_words = if width == 3 && wait != u32::MAX {
            3 * tiles_per_row * 64
        } else {
            0
        };
        let raw = gpu.floats(3 * capacity + tie_words)?;
        let tiles = gpu.floats(capacity * tiles_per_row * LIVE_ROW)?;
        let rows = gpu.host(max_rows.max(width) * LIVE_ROW)?;
        let terminals = if capture_width(width) && wait != u32::MAX {
            width
        } else {
            1
        };
        let path = gpu.host((2 * width + terminals) * beam.cache * 2)?;
        Ok(Self {
            beam,
            capacity,
            vocab,
            eos,
            wait,
            tiles_per_row,
            mask: mask.clone(),
            raw,
            tiles,
            rows,
            path,
        })
    }
    pub fn classify(
        &self,
        b: &mut Batch<'_>,
        w: &Tensor,
        x: &Buffer,
        count: u32,
        args: Classify<'_>,
    ) -> Result<()> {
        let beam = &self.beam;
        let Classify {
            first,
            final_arrival,
            start,
            targets,
        } = args;
        let target = if targets.is_some() { start } else { 0 };
        if count == 0
            || count > self.capacity
            || u64::from(target + count) * u64::from(LIVE_ROW) * 4 > self.rows.size()
            || self.vocab != w.spec.rows
            || u64::from(start + count) * u64::from(w.spec.cols) * 4 > x.size()
        {
            return Err(invalid("Invalid live classifier projection"));
        }
        let mut push = [
            self.vocab,
            self.eos,
            self.wait,
            beam.width,
            self.tiles_per_row,
            u32::from(final_arrival),
            u32::from(first),
            beam.budget,
            beam.cache,
            u32::from(targets.is_some()),
            w.spec.cols,
            start,
            0,
            self.vocab,
            target,
            0,
            beam.first_grid,
            count,
        ];
        let mut buffers = [
            None,
            Some(x),
            Some(&self.mask),
            Some(&self.tiles),
            Some(&self.raw),
            Some(&self.rows),
            targets,
            Some(&beam.control),
        ];
        for s in &w.shards {
            buffers[0] = Some(&s.buf);
            push[12] = s.first;
            push[13] = s.rows;
            b.dispatch(
                k("sirloin_classifier", 0)
                    .bits(w.spec.bits)
                    .fusion(if self.wait == u32::MAX { 0 } else { 3 }),
                &buffers,
                &push,
                [s.rows.div_ceil(128), count.div_ceil(4), 1],
            )?;
        }
        b.dispatch(k("sirloin_classifier", 2), &buffers, &push, [count, 1, 1])
    }
    pub fn advance(
        &self,
        b: &mut Batch<'_>,
        draft: Option<(&Buffer, u32)>,
        capture: bool,
    ) -> Result<()> {
        let beam = &self.beam;
        let verified = draft.map_or(0, |(_, n)| n);
        if capture && (!capture_width(beam.width) || self.wait == u32::MAX || verified != 0) {
            return Err(invalid("Invalid live beam capture"));
        }
        if verified != 0 && (beam.width != 1 || verified > self.capacity || verified > beam.budget)
        {
            return Err(invalid("Invalid greedy draft"));
        }
        b.dispatch(
            k("sirloin_classifier", if verified == 0 { 3 } else { 4 }),
            bind![
                draft.map(|(buf, _)| buf),
                None,
                None,
                None,
                &self.path,
                &self.rows,
                &beam.ancestry,
                &beam.control
            ],
            &[
                self.vocab,
                self.eos,
                self.wait,
                beam.width,
                self.tiles_per_row,
                0,
                0,
                beam.budget,
                beam.cache,
                0,
                0,
                0,
                0,
                0,
                0,
                verified,
                beam.first_grid,
                u32::from(capture),
            ],
            [1; 3],
        )
    }
    pub fn result(&self, committed: &[i32]) -> Result<DecodeOutput> {
        let beam = &self.beam;
        beam.steps()?;
        let h = beam.control.read::<u32>(5, 0)?;
        let (len, bank) = (h[3], h[4]);
        if len > beam.budget || bank > 2 * beam.width {
            return Err(backend("Invalid beam ancestry link"));
        }
        Ok(self.read_path(committed, bank, len)?.hypothesis)
    }
    pub fn candidates(&self, committed: &[i32]) -> Result<Vec<LiveBeamCandidate>> {
        let beam = &self.beam;
        beam.steps()?;
        let count = beam.control.read::<u32>(1, 24)?[0] as usize;
        if !capture_width(beam.width) || self.wait == u32::MAX || count > beam.width as usize {
            return Err(backend("Invalid live terminal count"));
        }
        let terminal = beam
            .control
            .read::<u32>(16, (beam.first_grid - 32) as usize)?;
        (0..count)
            .map(|i| {
                let len = terminal[i];
                if len >= beam.budget || !f32::from_bits(terminal[8 + i]).is_finite() {
                    return Err(backend("Invalid live terminal"));
                }
                self.read_path(committed, 2 * beam.width + i as u32, len)
            })
            .collect()
    }
    fn read_path(&self, committed: &[i32], bank: u32, len: u32) -> Result<LiveBeamCandidate> {
        let beam = &self.beam;
        let words = self.path.read::<u32>(
            (2 * (len + u32::from(len < beam.budget))) as usize,
            (2 * bank * beam.cache) as usize,
        )?;
        let mut out = DecodeOutput {
            token_ids: committed.to_vec(),
            token_logprobs: vec![0.; committed.len()],
            ..Default::default()
        };
        let mut total = 0.;
        for i in 0..len as usize {
            let token = words[i * 2];
            let lp = f32::from_bits(words[i * 2 + 1]);
            if token >= self.eos || !lp.is_finite() {
                return Err(backend("Invalid lexical edge"));
            }
            out.token_ids.push(token as i32);
            out.token_logprobs.push(lp);
            total += f64::from(lp);
        }
        if len != 0 {
            out.mean_logprob = (total / f64::from(len)) as f32;
        }
        out.stop = Some(if len == beam.budget {
            StopReason::Budget
        } else {
            let id = words[2 * len as usize];
            let stop_lp = f32::from_bits(words[2 * len as usize + 1]);
            if !stop_lp.is_finite() {
                return Err(backend("Nonfinite Whisper stop probability"));
            }
            total += f64::from(stop_lp);
            if id == self.eos {
                StopReason::Eos
            } else if id == self.wait {
                StopReason::Wait
            } else {
                return Err(backend("Invalid Whisper stop token"));
            }
        });
        Ok(LiveBeamCandidate {
            hypothesis: out,
            acoustic_tail_sum: total,
        })
    }
    pub fn forced_average(&self, n: u32) -> Result<f32> {
        let rows = self.rows.read::<f32>((n * LIVE_ROW) as usize, 0)?;
        let total = rows
            .chunks(LIVE_ROW as usize)
            .map(|r| f64::from(r[0]))
            .sum::<f64>();
        if n == 0 || !total.is_finite() {
            return Err(backend("Invalid forced tail score"));
        }
        Ok((total / f64::from(n)) as f32)
    }
}

pub(crate) struct Turn {
    pub beam: Beam,
    pub logits: Buffer,
    mask: Buffer,
    tiles: Buffer,
    rows: Buffer,
    history: Buffer,
    scores: Buffer,
    push: [u32; 8],
}
impl Turn {
    pub fn new(
        gpu: &Arc<Device>,
        beam: Beam,
        tokenizer: &WhisperTokenizer,
        mask: &Buffer,
    ) -> Result<Self> {
        let vocab = tokenizer.mask.len() as u32;
        let nt = vocab.div_ceil(128);
        let width = beam.width;
        if !matches!(width, 8 | 16) || nt > 512 {
            return Err(invalid("Invalid TurnSearch beam or vocabulary"));
        }
        let push = [
            vocab,
            tokenizer.eos,
            width,
            nt,
            beam.prefix,
            beam.cache,
            beam.budget,
            beam.first_grid,
        ];
        let history = gpu.host(48.min(beam.cache - beam.prefix) * 5 * width)?;
        let mut result = Self {
            beam,
            logits: gpu.floats(vocab * width)?,
            mask: mask.clone(),
            tiles: gpu.floats(nt * 6 * width)?,
            rows: gpu.host(TURN_ROW * width)?,
            history,
            scores: gpu.host(32u32)?,
            push,
        };
        result.restart(result.beam.budget)?;
        Ok(result)
    }
    pub fn restart(&mut self, n: u32) -> Result<()> {
        if u64::from(20 * n * self.beam.width) > self.history.size() {
            return Err(invalid("TurnSearch history overflow"));
        }
        self.beam.restart(n, self.beam.prefix)?;
        self.push[6] = n;
        let mut values = [0f32; 32];
        values[16..].fill(f32::NEG_INFINITY);
        self.scores.write(&values, 0)
    }
    pub fn advance(&self, b: &mut Batch<'_>, count: u32) -> Result<()> {
        let inputs = bind![
            &self.logits,
            &self.mask,
            &self.tiles,
            &self.rows,
            None,
            None,
            None,
            &self.beam.control
        ];
        b.dispatch(
            k("turn_search", 0),
            inputs,
            &self.push,
            [self.push[3], count, 1],
        )?;
        b.dispatch(k("turn_search", 1), inputs, &self.push, [count, 1, 1])?;
        b.dispatch(
            k("turn_search", 2),
            bind![
                None,
                &self.beam.ancestry,
                &self.history,
                &self.rows,
                &self.scores,
                None,
                None,
                &self.beam.control
            ],
            &self.push,
            [1; 3],
        )
    }
    pub fn finished(&self, tok: &WhisperTokenizer) -> Result<Vec<TurnCandidate>> {
        let width = self.beam.width as usize;
        let count = self.beam.steps()? as usize * width;
        let links = self.history.read::<u32>(count * 5, 0)?;
        let score = |i: usize| f32::from_bits(links[5 * i]);
        let mut order = (0..count)
            .filter(|&i| score(i).is_finite())
            .collect::<Vec<_>>();
        order.sort_by(|&a, &b| score(b).partial_cmp(&score(a)).unwrap());
        order.truncate(width);
        order
            .into_iter()
            .map(|end| {
                let mut parent = end % width;
                let mut raw_logprob = f64::from(f32::from_bits(links[end * 5 + 1]));
                let mut tokens = vec![0; end / width];
                for i in (0..tokens.len()).rev() {
                    let base = (i * width + parent) * 5;
                    raw_logprob += f64::from(f32::from_bits(links[base + 2]));
                    let token = links[base + 3];
                    parent = links[base + 4] as usize;
                    if token >= tok.eos || parent >= width {
                        return Err(backend("Invalid turn ancestry"));
                    }
                    tokens[i] = token as i32;
                }
                if !raw_logprob.is_finite() {
                    return Err(backend("Nonfinite TurnSearch probability"));
                }
                Ok(TurnCandidate {
                    text: tok.text(&tokens)?,
                    tokens,
                    raw_logprob,
                })
            })
            .collect()
    }
}

#[cfg(test)]
#[path = "../tests/kernels/search.rs"]
mod tests;
