//! Word-stable displays and the reference Whisper search on backend logits.
#![forbid(unsafe_code)]
use crate::tokenizer::{normalized_words, Tokens, WhisperTokenizer};
use crate::{invalid, BciError, DecodeOutput, DecodePolicy, Result, StopReason, TurnCandidate};
use std::collections::VecDeque;

pub fn word_edits<T: Eq>(a: &[T], b: &[T]) -> usize {
    let common = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let (a, b) = (&a[common..], &b[common..]);
    let suffix = a
        .iter()
        .rev()
        .zip(b.iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    let (a, b) = (&a[..a.len() - suffix], &b[..b.len() - suffix]);
    let (a, b) = if a.len() < b.len() { (b, a) } else { (a, b) };
    let mut row: Vec<_> = (0..=b.len()).collect();
    for word in a {
        let mut diag = row[0];
        row[0] += 1;
        for (j, other) in b.iter().enumerate() {
            let prev = row[j + 1];
            row[j + 1] = if word == other {
                diag
            } else {
                1 + diag.min(prev).min(row[j])
            };
            diag = prev;
        }
    }
    row[b.len()]
}

#[derive(Clone, Debug)]
pub struct SearchPolicy {
    mode: DecodePolicy,
    recent: VecDeque<Tokens>,
    pub committed: Tokens,
    pub display: Tokens,
}

impl Default for SearchPolicy {
    fn default() -> Self {
        Self::new(DecodePolicy::ConfLa3)
    }
}

impl SearchPolicy {
    pub fn new(mode: DecodePolicy) -> Self {
        Self {
            mode,
            recent: VecDeque::with_capacity(3),
            committed: Vec::new(),
            display: Vec::new(),
        }
    }
    pub fn reset(&mut self) {
        self.committed.clear();
        self.display.clear();
        self.recent.clear();
    }

    pub(crate) fn uncommitted(&self) -> &[i32] {
        &self.display[self.committed.len()..]
    }

    pub fn spans(ids: &[i32], tokenizer: &WhisperTokenizer) -> Result<Vec<(usize, usize)>> {
        let mut spans = Vec::new();
        let mut previous = Vec::new();
        let mut start = 0;
        for i in 0..ids.len() {
            let words = normalized_words(&tokenizer.text(&ids[..=i])?);
            if words.len() > previous.len() {
                if !previous.is_empty() {
                    spans.push((start, i));
                    start = i;
                }
                for _ in previous.len() + 1..words.len() {
                    spans.push((start, i + 1));
                    start = i + 1;
                }
                previous = words;
            } else if !previous.is_empty() && !words.is_empty() && previous.last() != words.last() {
                previous = words;
            }
        }
        if !previous.is_empty() {
            spans.push((start, ids.len()));
        }
        Ok(spans)
    }

    /// score receives the uncommitted continuation, oldest first. Both tails
    /// must be forced against the same committed prompt and current encoder.
    pub fn update(
        &mut self,
        hyp: &DecodeOutput,
        final_arrival: bool,
        tokenizer: &WhisperTokenizer,
        mut score: impl FnMut(&[i32]) -> Result<f64>,
    ) -> Result<()> {
        self.update_with_scorer(hyp, final_arrival, tokenizer, Some(&mut score))
    }

    /// A joint live decision already compared both tails. It still needs
    /// the same agreement window and confidence tests for commitment.
    pub(crate) fn update_with_scorer(
        &mut self,
        hyp: &DecodeOutput,
        final_arrival: bool,
        tokenizer: &WhisperTokenizer,
        score: Option<&mut TailScorer<'_>>,
    ) -> Result<()> {
        let ids = &hyp.token_ids;
        if ids.len() != hyp.token_logprobs.len()
            || !ids.starts_with(&self.committed)
            || !self.display.starts_with(&self.committed)
            || ids.iter().any(|&id| id as usize >= tokenizer.bytes.len())
            || hyp.token_logprobs.iter().any(|v| !v.is_finite())
        {
            return Err(BciError::Backend(
                "invalid hypothesis or committed prefix".into(),
            ));
        }
        if final_arrival {
            self.display.clone_from(ids);
            self.committed.clone_from(ids);
            return Ok(());
        }
        if self.mode == DecodePolicy::Unconstrained {
            self.display.clone_from(ids);
            return Ok(());
        }
        let mut accept = true;
        if let Some(score) = score.filter(|_| self.mode == DecodePolicy::ConfLa3) {
            let old = normalized_words(&tokenizer.text(&self.display)?);
            let proposed = normalized_words(&tokenizer.text(ids)?);
            if !proposed.starts_with(&old) {
                let previous = score(&self.display[self.committed.len()..])?;
                let current = score(&ids[self.committed.len()..])?;
                if !previous.is_finite() || !current.is_finite() {
                    return Err(BciError::Backend("nonfinite forced tail score".into()));
                }
                accept = current - previous >= 0.15;
            }
        }
        if accept {
            self.display.clone_from(ids);
        }
        // Even a rejected proposal participates in the agreement window.
        if self.recent.len() == 3 {
            self.recent.pop_front();
        }
        self.recent.push_back(ids.clone());
        if self.recent.len() != 3 {
            return Ok(());
        }
        let mut limit = self.display.len();
        for row in &self.recent {
            limit = limit.min(
                self.display
                    .iter()
                    .zip(row)
                    .take_while(|(x, y)| x == y)
                    .count(),
            );
        }
        let mut end = self.committed.len();
        let boundaries = Self::spans(&self.display, tokenizer)?;
        // The final word may still grow. Only complete spans can be stable.
        for &(start, stop) in boundaries.iter().take(boundaries.len().saturating_sub(1)) {
            if stop <= end {
                continue;
            }
            if stop > limit {
                break;
            }
            if self.mode == DecodePolicy::ConfLa3 {
                let (mut sum, mut n) = (0f64, 0);
                for j in start..stop {
                    // Filtering in normalized_words retains only ASCII letters
                    // plus space, hyphen and apostrophe. Only letters count.
                    if tokenizer
                        .text(&self.display[j..=j])?
                        .bytes()
                        .any(|b| b.is_ascii_alphabetic())
                    {
                        sum += f64::from(hyp.token_logprobs[j]);
                        n += 1;
                    }
                }
                if n == 0 || sum < 0.75f64.ln() * f64::from(n) {
                    break;
                }
            }
            end = stop;
        }
        self.committed.clear();
        self.committed.extend_from_slice(&self.display[..end]);
        Ok(())
    }
}

type TailScorer<'a> = dyn FnMut(&[i32]) -> Result<f64> + 'a;

#[derive(Clone, Copy)]
struct Normalizer {
    peak: f32,
    log_mass: f32,
}
impl Normalizer {
    fn new(logits: &[f32], include: impl Fn(usize) -> bool) -> Result<Self> {
        let mut peak = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if include(i) {
                peak = peak.max(v);
            }
        }
        // Match the 32-lane reductions in the CPU and GPU paths.
        let mut totals = [0f32; 32];
        for (i, &v) in logits.iter().enumerate() {
            if include(i) {
                totals[i % 32] += (v - peak).exp();
            }
        }
        for stride in [16, 8, 4, 2, 1] {
            for i in 0..stride {
                totals[i] += totals[i + stride];
            }
        }
        let log_mass = totals[0].ln();
        if !peak.is_finite() || !log_mass.is_finite() {
            return Err(BciError::Backend("nonfinite Whisper logits".into()));
        }
        Ok(Self { peak, log_mass })
    }
    fn score(self, value: f32) -> f32 {
        (value - self.peak) - self.log_mass
    }
}

#[derive(Clone)]
struct Path {
    ids: Tokens,
    lp: Vec<f32>,
    score: f32,
    raw: f64,
    stop: StopReason,
}
struct Edge {
    parent: usize,
    id: usize,
    lp: f32,
    score: f32,
    raw: f32,
}

pub fn length_penalty(length: u32) -> f32 {
    (length as f64).powf(0.2) as f32
}

/// Reference search for backends exposing next-token logits. The callback
/// receives the entire current prompt, including Whisper control tokens.
pub struct WhisperSearch<'a> {
    tokenizer: &'a WhisperTokenizer,
    lexical: Vec<u8>,
    cache_size: usize,
    offline: bool,
}

impl<'a> WhisperSearch<'a> {
    pub fn new(tokenizer: &'a WhisperTokenizer, cache_size: u32, offline: bool) -> Result<Self> {
        let mut lexical = vec![0u8; tokenizer.bytes.len()];
        if tokenizer.eos_id <= 0
            || tokenizer.eos_id as usize >= lexical.len()
            || (!offline
                && (tokenizer.wait_id <= tokenizer.eos_id
                    || tokenizer.wait_id as usize >= lexical.len()))
            || tokenizer.prefix_tokens.is_empty()
            || tokenizer.prefix_tokens.len() > cache_size as usize
            || tokenizer
                .prefix_tokens
                .iter()
                .any(|&v| v as usize >= lexical.len())
        {
            return Err(invalid("invalid Whisper vocabulary or prompt"));
        }
        lexical[..tokenizer.eos_id as usize].fill(3);
        for &id in &tokenizer.suppress_tokens {
            *lexical
                .get_mut(id as usize)
                .ok_or_else(|| invalid("bad suppression ID"))? = 0;
        }
        for &id in &tokenizer.begin_suppress_tokens {
            *lexical
                .get_mut(id as usize)
                .ok_or_else(|| invalid("bad beginning suppression ID"))? &= 1;
        }
        Ok(Self {
            tokenizer,
            lexical,
            cache_size: cache_size as usize,
            offline,
        })
    }

    fn allowed(&self, i: usize, first: bool) -> bool {
        self.lexical
            .get(i)
            .is_some_and(|m| m & if first { 2 } else { 1 } != 0)
    }

    fn normalizers(
        &self,
        row: &[f32],
        first: bool,
        dual: bool,
    ) -> Result<(Normalizer, Normalizer)> {
        if row.len() != self.lexical.len() {
            return Err(BciError::Backend("incomplete Whisper logits".into()));
        }
        let full = Normalizer::new(row, |_| true)?;
        let allowed = if dual {
            Normalizer::new(row, |i| {
                i == self.tokenizer.eos_id as usize || self.allowed(i, first)
            })?
        } else {
            full
        };
        Ok((full, allowed))
    }

    fn best_lexical(&self, row: &[f32], first: bool, width: usize) -> Vec<usize> {
        let eos = self.tokenizer.eos_id as usize;
        if width == 3 && !self.offline && eos >= 3 {
            // Mirror partial_sort's three-element heap on FP16 ties.
            let value = |id| {
                if self.allowed(id, first) {
                    row[id]
                } else {
                    f32::NEG_INFINITY
                }
            };
            let sift = |heap: &mut [usize; 3]| {
                let child = if value(heap[1]) > value(heap[2]) {
                    2
                } else {
                    1
                };
                if value(heap[child]) <= value(heap[0]) {
                    heap.swap(0, child);
                }
            };
            let mut heap = [0, 1, 2];
            sift(&mut heap);
            for (id, &v) in row.iter().enumerate().take(eos).skip(3) {
                if self.allowed(id, first) && v > value(heap[0]) {
                    heap[0] = id;
                    sift(&mut heap);
                }
            }
            if value(heap[1]) <= value(heap[2]) {
                heap.swap(1, 2);
            }
            return [heap[1], heap[2], heap[0]]
                .into_iter()
                .filter(|&i| self.allowed(i, first))
                .collect();
        }
        let mut best: Vec<usize> = Vec::with_capacity(width + 1);
        for (i, &v) in row.iter().enumerate().take(eos) {
            if !self.allowed(i, first) || (best.len() == width && v <= row[best[width - 1]]) {
                continue;
            }
            let at = best.partition_point(|&j| row[j] >= v);
            best.insert(at, i);
            best.truncate(width);
        }
        best
    }

    pub fn decode(
        &self,
        prompt: &[i32],
        beam: u32,
        budget: u32,
        final_arrival: bool,
        logits: impl FnMut(&[i32]) -> Result<Vec<f32>>,
    ) -> Result<DecodeOutput> {
        let path = self
            .search(prompt, beam, budget, final_arrival, false, logits)?
            .remove(0);
        let skip = prompt.len() - self.tokenizer.prefix_tokens.len();
        let lp = &path.lp[skip..];
        let mean = if lp.is_empty() {
            -1e30
        } else {
            (lp.iter().map(|&v| f64::from(v)).sum::<f64>() / lp.len() as f64) as f32
        };
        Ok(DecodeOutput {
            text: self.tokenizer.text(&path.ids)?,
            token_ids: path.ids,
            token_logprobs: path.lp,
            mean_logprob: mean,
            stop: Some(path.stop),
            gate_open: true,
            ..Default::default()
        })
    }

    pub fn turn_nbest(
        &self,
        beam: u32,
        budget: u32,
        logits: impl FnMut(&[i32]) -> Result<Vec<f32>>,
    ) -> Result<Vec<TurnCandidate>> {
        if !matches!(beam, 8 | 16) || budget == 0 {
            return Err(invalid("expected beam 8 or 16 and nonzero budget"));
        }
        self.search(
            &self.tokenizer.prefix_tokens,
            beam,
            budget.min(48),
            true,
            true,
            logits,
        )?
        .into_iter()
        .map(|p| {
            Ok(TurnCandidate {
                text: self.tokenizer.text(&p.ids)?,
                tokens: p.ids,
                raw_logprob: p.raw,
            })
        })
        .collect()
    }

    /// The forced continuation also scores the trailing WAIT edge.
    pub fn score_forced_tail(
        &self,
        prompt: &[i32],
        tail: &[i32],
        mut logits: impl FnMut(&[i32]) -> Result<Vec<f32>>,
    ) -> Result<f32> {
        if self.offline
            || prompt.is_empty()
            || prompt.len() + tail.len() > self.cache_size
            || prompt
                .iter()
                .chain(tail)
                .any(|&id| id as usize >= self.lexical.len())
        {
            return Err(invalid("invalid forced suffix"));
        }
        let mut ids = prompt.to_vec();
        let mut total = 0.;
        for &id in tail.iter().chain(std::iter::once(&self.tokenizer.wait_id)) {
            let row = logits(&ids)?;
            let (full, _) = self.normalizers(&row, false, false)?;
            total += f64::from(full.score(row[id as usize]));
            ids.push(id);
        }
        Ok((total / (tail.len() + 1) as f64) as f32)
    }

    fn search(
        &self,
        prompt: &[i32],
        beam: u32,
        budget: u32,
        final_arrival: bool,
        nbest: bool,
        mut logits: impl FnMut(&[i32]) -> Result<Vec<f32>>,
    ) -> Result<Vec<Path>> {
        let tok = self.tokenizer;
        let width = beam as usize;
        if !prompt.starts_with(&tok.prefix_tokens)
            || prompt.len() > self.cache_size
            || prompt.iter().any(|&id| id as usize >= self.lexical.len())
            || !(1..=16).contains(&width)
        {
            return Err(invalid("invalid Whisper search parameters"));
        }
        let committed = &prompt[tok.prefix_tokens.len()..];
        let mut paths = vec![Path {
            ids: committed.to_vec(),
            lp: vec![0.; committed.len()],
            score: 0.,
            raw: 0.,
            stop: StopReason::Budget,
        }];
        let budget =
            budget.min((self.cache_size - prompt.len() + usize::from(self.offline)) as u32);
        if budget == 0 {
            return Ok(paths);
        }
        let bound = length_penalty(budget);
        let k = if nbest { width } else { 1 };
        let mut done: Vec<(f32, Path)> = Vec::new();
        let mut input = tok.prefix_tokens.clone();
        for step in 0..budget {
            let first = step == 0 && committed.is_empty();
            let penalty = length_penalty(step + 1);
            let mut children = Vec::new();
            for (i, path) in paths.iter().enumerate() {
                input.truncate(tok.prefix_tokens.len());
                input.extend_from_slice(&path.ids);
                let row = logits(&input)?;
                let (full, allowed) = self.normalizers(&row, first, nbest)?;
                let stop = if !final_arrival
                    && !self.offline
                    && row[tok.wait_id as usize] > row[tok.eos_id as usize]
                {
                    tok.wait_id
                } else {
                    tok.eos_id
                };
                let reason = if stop == tok.eos_id {
                    StopReason::Eos
                } else {
                    StopReason::Wait
                };
                let suppressed = self.offline
                    && (tok.suppress_tokens.contains(&stop)
                        || (first && tok.begin_suppress_tokens.contains(&stop)));
                let stop_lp = if suppressed {
                    f32::NEG_INFINITY
                } else {
                    full.score(row[stop as usize])
                };
                let top = self.best_lexical(&row, first, width);
                if width == 1 {
                    if top.is_empty() || full.score(row[top[0]]) < stop_lp {
                        if !stop_lp.is_finite() {
                            return Err(BciError::Backend(
                                "Whisper has no selectable tokens".into(),
                            ));
                        }
                        let mut result = path.clone();
                        result.stop = reason;
                        return Ok(vec![result]);
                    }
                } else if stop_lp.is_finite() {
                    let rank = (path.score + stop_lp) / penalty;
                    let at = done.partition_point(|(existing, _)| *existing >= rank);
                    if at < k {
                        let mut terminal = path.clone();
                        terminal.stop = reason;
                        terminal.raw += f64::from(allowed.score(row[stop as usize]));
                        done.insert(at, (rank, terminal));
                        done.truncate(k);
                    }
                }
                for id in top {
                    let lp = full.score(row[id]);
                    children.push(Edge {
                        parent: i,
                        id,
                        lp,
                        score: path.score + lp,
                        raw: allowed.score(row[id]),
                    });
                }
            }
            children.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            if children.is_empty()
                || (done.len() == k && children[0].score / bound <= done[k - 1].0)
                || (nbest && step + 1 == budget)
            {
                break;
            }
            paths = children
                .into_iter()
                .take(width)
                .map(|edge| {
                    let mut path = paths[edge.parent].clone();
                    path.ids.push(edge.id as i32);
                    path.lp.push(edge.lp);
                    path.score = edge.score;
                    path.raw += f64::from(edge.raw);
                    path
                })
                .collect();
            if step + 1 == budget {
                paths.truncate(1);
                return Ok(paths);
            }
        }
        if done.is_empty() {
            return Err(BciError::Backend("no completed Whisper path".into()));
        }
        Ok(done.into_iter().map(|(_, p)| p).collect())
    }
}
