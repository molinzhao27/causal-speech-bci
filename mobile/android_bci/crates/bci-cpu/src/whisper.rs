//! Shared Whisper encoder, prefix decoder, beam search, and ILME teacher.
use crate::kernels::{attention, axpy, gelu, half, sum32, whisper_gelu, Tensor, Weights};
use crate::kv::{Cross, KvBank, Storage};
use crate::tokenizer::WhisperTokenizer;
use crate::{
    invalid, BciError, DecodeOutput, LiveBeamCandidate, Result, StopReason, TurnCandidate,
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

pub(crate) struct Whisper {
    pub w: Weights,
    pub tokens: WhisperTokenizer,
    pub d: usize,
    pub heads: usize,
    pub enc_layers: usize,
    pub dec_layers: usize,
    cache: usize,
    offline: bool,
    dec_pos: Vec<f32>,
    lexical: Vec<u8>,
}

pub(crate) struct Streaming<'a> {
    pub bank: &'a mut KvBank,
    pub offset: usize,
    pub reserved: usize,
    pub scratch: &'a mut Tensor,
}

impl Whisper {
    pub fn new(
        w: Weights,
        tokens: WhisperTokenizer,
        mut dec_pos: Vec<f32>,
        heads: u32,
        layers: (u32, u32),
        cache: u32,
        offline: bool,
    ) -> Self {
        if !offline {
            for v in &mut dec_pos {
                *v = half(*v);
            }
        }
        let vocab = w.matrix("vocab").spec;
        let d = vocab.cols as usize;
        let mut lexical = vec![0u8; vocab.rows as usize];
        lexical[..tokens.eos as usize].fill(3);
        for &id in &tokens.suppress {
            lexical[id as usize] = 0;
        }
        for &id in &tokens.begin_suppress {
            lexical[id as usize] &= 1;
        }
        Self {
            w,
            tokens,
            d,
            heads: heads as usize,
            enc_layers: layers.0 as usize,
            dec_layers: layers.1 as usize,
            cache: cache as usize,
            offline,
            dec_pos,
            lexical,
        }
    }

    fn allowed(&self, id: i32, first: bool) -> bool {
        self.lexical
            .get(id as usize)
            .is_some_and(|&mask| mask & if first { 2 } else { 1 } != 0)
    }

    fn ff(&self, key: &str, x: &mut Tensor, single_steps: bool) {
        let norm = self.w.norm(&format!("{key}ff_ln"), x, false);
        let project = |name: &str, x: &Tensor| self.w.matrix(name).for_steps(single_steps).apply(x);
        let mut h = project(&format!("{key}fc1"), &norm);
        crate::pool::chunks(&mut h.data, 16384, |_, part| {
            for v in part {
                *v = if self.offline {
                    whisper_gelu(*v)
                } else {
                    gelu(*v)
                };
            }
        });
        x.add(&project(&format!("{key}fc2"), &h));
    }

    pub fn encoder(&self, mut x: Tensor, mut stream: Option<Streaming<'_>>) -> Result<Tensor> {
        let mut local = Tensor::default();
        let d = self.d;
        for i in 0..self.enc_layers {
            let key = format!("enc.{i}.");
            let norm = self.w.norm(&format!("{key}self_ln"), &x, false);
            let qkv = self.w.linear(&format!("{key}qkv"), &norm);
            let queries = || {
                let mut q = Tensor::new(x.rows, d);
                for t in 0..x.rows {
                    q.row_mut(t).copy_from_slice(&qkv.row(t)[..d]);
                }
                q
            };
            let y = if let Some(s) = &mut stream {
                for t in 0..x.rows {
                    s.bank.put(i, s.offset + t, &qkv.row(t)[d..])?;
                }
                s.bank
                    .attend(&qkv, i, s.offset + x.rows, s.reserved, self.offline)
                    .unwrap_or_else(|| {
                        s.bank
                            .visible_into(s.scratch, i, s.offset + x.rows, s.reserved, 0);
                        attention(
                            &queries(),
                            s.scratch,
                            self.heads,
                            self.offline,
                            s.scratch.rows - x.rows + 1,
                        )
                    })
            } else {
                local.resize(x.rows, 2 * d);
                for t in 0..x.rows {
                    local.row_mut(t).copy_from_slice(&qkv.row(t)[d..]);
                }
                attention(&queries(), &local, self.heads, self.offline, 0)
            };
            x.add(&self.w.linear(&format!("{key}out"), &y));
            self.ff(&key, &mut x, false);
        }
        Ok(self.w.norm("enc.ln", &x, false))
    }

    pub fn project_cross(&self, hidden: &Tensor, cross: &mut KvBank, offset: usize) -> Result<()> {
        let w = self.w.matrix("cross_kv");
        let mut kv = Tensor::new(hidden.rows, 2 * self.d);
        for i in 0..self.dec_layers {
            w.project(hidden, &mut kv, 2 * self.d * i, 1, false);
            for t in 0..hidden.rows {
                cross.put(i, offset + t, kv.row(t))?;
            }
        }
        Ok(())
    }

    pub fn decoder<'a>(
        &'a self,
        source: &'a Cross,
        mode: Storage,
        round_logits: bool,
    ) -> Decoder<'a> {
        assert_eq!(source.layers.len(), self.dec_layers);
        Decoder {
            model: self,
            source,
            mode,
            round_logits,
        }
    }
}

#[derive(Clone, Copy)]
struct Normalizer {
    peak: f32,
    log_mass: f32,
}

impl Normalizer {
    fn new(row: &[f32], model: &Whisper, first: bool, masked: bool) -> Result<Self> {
        let include =
            |i: usize| !masked || i == model.tokens.eos as usize || model.allowed(i as i32, first);
        let mut peak = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if include(i) {
                peak = peak.max(v);
            }
        }
        let mut totals = [0.0; 32];
        for (i, &v) in row.iter().enumerate() {
            if include(i) {
                totals[i % 32] += (v - peak).exp();
            }
        }
        let log_mass = sum32(&totals).ln();
        if !peak.is_finite() || !log_mass.is_finite() {
            return Err(BciError::Backend("Nonfinite Whisper logits".into()));
        }
        Ok(Self { peak, log_mass })
    }
    fn lp(self, value: f32) -> f32 {
        (value - self.peak) - self.log_mass
    }
}

fn best_lexical(model: &Whisper, row: &[f32], first: bool, width: usize) -> Vec<i32> {
    let valid = |id| model.allowed(id, first);
    let mut ids = Vec::with_capacity(width + 1);
    if width == 3 && !model.offline {
        // Reproduce the three-element partial-sort heap, including its
        // deterministic handling of ties after live logit rounding.
        let mut heap = [0, 1, 2];
        let value = |id| {
            if valid(id) {
                row[id as usize]
            } else {
                f32::NEG_INFINITY
            }
        };
        let sift = |h: &mut [i32; 3]| {
            let child = if value(h[1]) > value(h[2]) { 2 } else { 1 };
            if value(h[child]) <= value(h[0]) {
                h.swap(child, 0);
            }
        };
        sift(&mut heap);
        for id in 3..model.tokens.eos {
            if valid(id) && row[id as usize] > value(heap[0]) {
                heap[0] = id;
                sift(&mut heap);
            }
        }
        if value(heap[1]) <= value(heap[2]) {
            heap.swap(1, 2);
        }
        for n in [1, 2, 0] {
            if valid(heap[n]) {
                ids.push(heap[n]);
            }
        }
    } else {
        for id in 0..model.tokens.eos {
            let score = row[id as usize];
            if !valid(id) || (ids.len() == width && score <= row[ids[width - 1] as usize]) {
                continue;
            }
            let at = ids.partition_point(|&i| score <= row[i as usize]);
            ids.insert(at, id);
            ids.truncate(width);
        }
    }
    ids
}

// Prefixes are immutable after a layer is written. Shared ancestry is local
// to one decoder call and is released as soon as all descendants are pruned.
type State = Rc<Node>;
struct Node {
    parent: Option<State>,
    pos: usize,
    kv: RefCell<KvBank>,
}
struct Batch {
    states: Vec<State>,
    hidden: Tensor,
}

pub(crate) struct Decoder<'a> {
    model: &'a Whisper,
    source: &'a Cross,
    mode: Storage,
    round_logits: bool,
}

fn chain(count: usize) -> Vec<Option<usize>> {
    (0..count).map(|i| i.checked_sub(1)).collect()
}

impl Decoder<'_> {
    fn append(
        &self,
        ids: &[i32],
        parents: &[Option<State>],
        local: &[Option<usize>],
        single_steps: bool,
    ) -> Result<Batch> {
        let model = self.model;
        let d = model.d;
        let w = &model.w;
        let project = |name: &str, x: &Tensor| w.matrix(name).for_steps(single_steps).apply(x);
        let vocab = w.matrix("vocab");
        let mut states: Vec<State> = Vec::with_capacity(ids.len());
        let mut x = Tensor::new(ids.len(), d);
        for (t, &id) in ids.iter().enumerate() {
            let parent = if let Some(&Some(at)) = local.get(t) {
                Some(states[at].clone())
            } else {
                parents.get(t).cloned().flatten()
            };
            let pos = parent.as_ref().map_or(0, |p| p.pos + 1);
            if id < 0 || id as u32 >= vocab.spec.rows || pos >= model.cache {
                return Err(invalid("Whisper input exceeds vocabulary or decoder cache"));
            }
            let kv = KvBank::new(
                model.dec_layers,
                model.heads,
                d / model.heads,
                1,
                0,
                self.mode,
            )?;
            states.push(Rc::new(Node {
                parent,
                pos,
                kv: RefCell::new(kv),
            }));
            vocab.unpack(id as usize, x.row_mut(t));
            axpy(1.0, &model.dec_pos[pos * d..(pos + 1) * d], x.row_mut(t));
        }
        let mut self_kv = Tensor::default();
        let mut query = Tensor::default();
        #[cfg(target_arch = "aarch64")]
        let mut frames = Vec::new();
        for (layer, cross) in self.source.layers.iter().enumerate() {
            let key = format!("dec.{layer}.");
            let qkv = project(
                &format!("{key}qkv"),
                &w.norm(&format!("{key}self_ln"), &x, false),
            );
            let mut h = Tensor::new(x.rows, d);
            for (t, state) in states.iter().enumerate() {
                state.kv.borrow_mut().put(layer, 0, &qkv.row(t)[d..])?;
                #[cfg(target_arch = "aarch64")]
                if self.mode.direct(d / model.heads) {
                    // Keep borrows local to this path, newest first. Release
                    // all before an ancestor's next layer is written.
                    let mut ancestor = Some(state.as_ref());
                    while let Some(node) = ancestor {
                        frames.push(node.kv.borrow());
                        ancestor = node.parent.as_deref();
                    }
                    crate::arm::attention::Tile {
                        q: &qkv.row(t)[..d],
                        stride: d,
                        visible: frames.len(),
                        causal: false,
                        offline: model.offline,
                    }
                    .packed::<1>(
                        self.mode,
                        |i| frames[state.pos - i].frame(layer, 0),
                        &mut [h.row_mut(t)],
                    );
                    frames.clear();
                    continue;
                }
                query.resize(1, d);
                self_kv.resize(state.pos + 1, 2 * d);
                let mut ancestor = Some(state.as_ref());
                while let Some(node) = ancestor {
                    node.kv.borrow().read(layer, 0, self_kv.row_mut(node.pos));
                    ancestor = node.parent.as_deref();
                }
                query.data.copy_from_slice(&qkv.row(t)[..d]);
                let y = attention(&query, &self_kv, model.heads, model.offline, 0);
                h.row_mut(t).copy_from_slice(&y.data);
            }
            x.add(&project(&format!("{key}out"), &h));
            let q = project(
                &format!("{key}cross_q"),
                &w.norm(&format!("{key}cross_ln"), &x, false),
            );
            let h = crate::kernels::attention_impl(
                &q,
                cross,
                model.heads,
                model.offline,
                0,
                single_steps,
            );
            x.add(&project(&format!("{key}cross_out"), &h));
            model.ff(&key, &mut x, single_steps);
        }
        #[cfg(target_arch = "aarch64")]
        drop(frames);
        Ok(Batch {
            states,
            hidden: w.norm("dec.ln", &x, false),
        })
    }

    fn prefix(&self, ids: &[i32]) -> Result<Batch> {
        if ids.is_empty() || ids.len() > self.model.cache {
            return Err(invalid("Invalid decoder prefill length"));
        }
        self.append(ids, &[], &chain(ids.len()), false)
    }

    fn logits(&self, hidden: &Tensor, single_steps: bool) -> Tensor {
        let mut vocab = self.model.w.matrix("vocab").for_steps(single_steps);
        vocab.classifier = !self.model.offline;
        let mut result = vocab.apply(hidden);
        // Live fusion=3 materializes a binary16 classifier boundary. Turn
        // search and teacher use fusion=0, retaining the FP32 classifier.
        if self.round_logits {
            for v in &mut result.data {
                *v = half(*v);
            }
        }
        result
    }

    pub fn forced(&self, ids: &[i32]) -> Result<Vec<f32>> {
        Ok(self.logits(&self.prefix(ids)?.hidden, false).data)
    }

    pub fn score_tail(&self, base: &[i32], tail: &[i32]) -> Result<f32> {
        let wait = self.model.tokens.wait;
        if wait < 0 || base.is_empty() || base.len() + tail.len() > self.model.cache {
            return Err(invalid("Invalid forced suffix"));
        }
        let hidden = self.prefix(&[base, tail].concat())?.hidden;
        let scores = self.logits(&hidden.slice(base.len() - 1, tail.len() + 1), false);
        let mut total = 0.0;
        for (t, &token) in tail.iter().chain([&wait]).enumerate() {
            let row = scores.row(t);
            total +=
                f64::from(Normalizer::new(row, self.model, false, false)?.lp(row[token as usize]));
        }
        Ok((total / (tail.len() + 1) as f64) as f32)
    }
}

#[derive(Clone)]
struct Path {
    ids: Vec<i32>,
    lp: Vec<f32>,
    score: f32,
    raw: f64,
    stop: StopReason,
}

impl Path {
    fn output(&self, model: &Whisper, skip: usize) -> DecodeOutput {
        let tail = &self.lp[skip..];
        let mean_logprob = if tail.is_empty() {
            -1e30
        } else {
            (tail.iter().map(|&v| f64::from(v)).sum::<f64>() / tail.len() as f64) as f32
        };
        DecodeOutput {
            token_ids: self.ids.clone(),
            token_logprobs: self.lp.clone(),
            text: model.tokens.text(&self.ids),
            stop: Some(self.stop),
            mean_logprob,
            gate_open: true,
            ..Default::default()
        }
    }
}

struct Child {
    parent: usize,
    id: i32,
    lp: f32,
    score: f32,
    raw: f32,
}

pub(crate) enum NBest<'a> {
    Turn(&'a mut Vec<TurnCandidate>),
    Live(&'a mut Vec<LiveBeamCandidate>),
}

impl Decoder<'_> {
    pub fn search(
        &self,
        prompt: &[i32],
        beam: u32,
        budget: u32,
        final_arrival: bool,
        draft: &[i32],
        finished: Option<NBest<'_>>,
    ) -> Result<DecodeOutput> {
        let model = self.model;
        let tok = &model.tokens;
        let prefix_len = tok.prefix.len();
        let width = beam as usize;
        let turn = matches!(finished, Some(NBest::Turn(_)));
        let live = matches!(finished, Some(NBest::Live(_)));
        if prompt.len() > model.cache
            || !prompt.starts_with(&tok.prefix)
            || !(1..=16).contains(&width)
            || prompt.iter().any(|&id| id as usize >= model.lexical.len())
            || (turn && (!final_arrival || width == 1))
        {
            return Err(invalid("Invalid Whisper search parameters"));
        }
        let budget = (budget as usize).min(model.cache - prompt.len() + usize::from(model.offline));
        let skip = prompt.len() - prefix_len;
        let mut paths = vec![Path {
            ids: prompt[prefix_len..].to_vec(),
            lp: vec![0.0; skip],
            score: 0.0,
            raw: 0.0,
            stop: StopReason::Budget,
        }];
        if budget == 0 {
            return Ok(paths[0].output(model, skip));
        }
        // The last emitted token needs no subsequent classifier row.
        let n = if width == 1 {
            draft
                .iter()
                .take(15.min(budget - 1))
                .take_while(|&&id| model.allowed(id, false))
                .count()
        } else {
            0
        };
        let draft = &draft[..n];
        let pref = if draft.is_empty() {
            self.prefix(prompt)?
        } else if prompt.len() < 8 && !model.w.matrix("vocab").fast_int8 {
            // Short prompts already use the single-token reductions. Share
            // one causal prefill across the prompt and all proposed tokens.
            let ids = [prompt, draft].concat();
            self.append(&ids, &[], &chain(ids.len()), true)?
        } else {
            // Long prompts use GEMM. Fast-int8 quantizes only individual
            // steps. Preserve the original prompt and batch just the tail.
            let mut pref = self.prefix(prompt)?;
            let parent = [pref.states.last().cloned()];
            let next = self.append(draft, &parent, &chain(n), true)?;
            pref.states.extend(next.states);
            pref.hidden.data.extend(next.hidden.data);
            pref.hidden.rows += n;
            pref
        };
        let start = prompt.len() - 1;
        let proposal = self.logits(&pref.hidden.slice(start, n + 1), n != 0);
        let mut states = vec![pref.states[start].clone()];
        let mut scores: Option<Tensor> = None;
        let bound = (budget as f64).powf(0.2) as f32;
        let mut done: Vec<(f32, Path)> = Vec::new();
        let k = if finished.is_some() { width } else { 1 };
        let capture = |paths: &[(f32, Path)], finished: Option<NBest<'_>>| {
            if let Some(NBest::Live(dest)) = finished {
                // Live paths use full-normalizer probabilities. raw includes
                // the selected WAIT/EOS and excludes committed lexical IDs.
                dest.extend(paths.iter().map(|(_, p)| LiveBeamCandidate {
                    hypothesis: p.output(model, skip),
                    acoustic_tail_sum: p.raw,
                }));
            }
        };
        for step in 0..budget {
            let first = step == 0 && skip == 0;
            let penalty = ((step + 1) as f64).powf(0.2) as f32;
            let mut children = Vec::with_capacity(paths.len() * width);
            for (i, path) in paths.iter_mut().enumerate() {
                let row = scores
                    .as_ref()
                    .map_or_else(|| proposal.row(step), |s| s.row(i));
                let full = Normalizer::new(row, model, first, false)?;
                let allowed = if turn {
                    Normalizer::new(row, model, first, true)?
                } else {
                    full
                };
                let stop = if !final_arrival
                    && tok.wait >= 0
                    && row[tok.wait as usize] > row[tok.eos as usize]
                {
                    tok.wait
                } else {
                    tok.eos
                };
                let stop_lp = if model.offline
                    && (tok.suppress.contains(&stop)
                        || (first && tok.begin_suppress.contains(&stop)))
                {
                    f32::NEG_INFINITY
                } else {
                    full.lp(row[stop as usize])
                };
                let reason = if stop == tok.eos {
                    StopReason::Eos
                } else {
                    StopReason::Wait
                };
                let top = best_lexical(model, row, first, width);
                if width == 1 {
                    if top.is_empty() || full.lp(row[top[0] as usize]) < stop_lp {
                        if !stop_lp.is_finite() {
                            return Err(BciError::Backend(
                                "Whisper has no selectable tokens".into(),
                            ));
                        }
                        path.stop = reason;
                        return Ok(path.output(model, skip));
                    }
                } else if stop_lp.is_finite() {
                    let rank = (path.score + stop_lp) / penalty;
                    if done.len() < k || rank > done[k - 1].0 {
                        let at = done.partition_point(|(r, _)| *r >= rank);
                        let mut terminal = path.clone();
                        terminal.stop = reason;
                        terminal.raw += f64::from(allowed.lp(row[stop as usize]));
                        done.insert(at, (rank, terminal));
                        done.truncate(k);
                    }
                }
                for id in top {
                    let lp = full.lp(row[id as usize]);
                    children.push(Child {
                        parent: i,
                        id,
                        lp,
                        score: path.score + lp,
                        raw: allowed.lp(row[id as usize]),
                    });
                }
            }
            // Stable ties retain lexical and parent insertion order. Ranking
            // uses the full normalizer. Only returned raw scores use allowed.
            children.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            if children.is_empty()
                || (done.len() == k && children[0].score / bound <= done[k - 1].0)
                || (live
                    && step + 1 == budget
                    && !done.is_empty()
                    && children[0].score / bound <= done[0].0)
                || (turn && step + 1 == budget)
            {
                break;
            }
            children.truncate(width);
            let mut next = Vec::with_capacity(children.len());
            let mut ids = Vec::with_capacity(children.len());
            let mut parents = Vec::with_capacity(children.len());
            for child in children {
                ids.push(child.id);
                parents.push(Some(states[child.parent].clone()));
                let mut path = paths[child.parent].clone();
                path.ids.push(child.id);
                path.lp.push(child.lp);
                path.score = child.score;
                path.raw += f64::from(child.raw);
                next.push(path);
            }
            paths = next;
            if step + 1 == budget {
                capture(&done, finished);
                return Ok(paths[0].output(model, skip));
            }
            if scores.is_none() && draft.get(step) == Some(&ids[0]) {
                states = vec![pref.states[start + step + 1].clone()];
            } else {
                let batch = self.append(&ids, &parents, &[], false)?;
                states = batch.states;
                scores = Some(self.logits(&batch.hidden, false));
            }
        }
        let Some((_, winner)) = done.first() else {
            return Err(BciError::Backend("No completed Whisper path".into()));
        };
        if let Some(NBest::Turn(candidates)) = finished {
            for (_, path) in &done {
                candidates.push(TurnCandidate {
                    tokens: path.ids.clone(),
                    raw_logprob: path.raw,
                    text: tok.text(&path.ids),
                });
            }
        } else {
            capture(&done, finished);
        }
        Ok(winner.output(model, skip))
    }

    /// Causal and bidirectional N-best must use the same lexical mask,
    /// FP32 classifier and final EOS as the teacher-forced missing paths.
    pub fn turn_search(&self, beam: u32, max_new: u32) -> Result<Vec<TurnCandidate>> {
        let mut finished = Vec::new();
        self.search(
            &self.model.tokens.prefix,
            beam,
            max_new.min(48),
            true,
            &[],
            Some(NBest::Turn(&mut finished)),
        )?;
        Ok(finished)
    }

    pub fn teacher(&self, paths: &[Vec<i32>]) -> Result<Vec<f64>> {
        if paths.is_empty() {
            return Ok(Vec::new());
        }
        let model = self.model;
        let prompt = &model.tokens.prefix;
        let root = prompt.len() - 1;
        let mut ids = prompt.clone();
        let mut parents = chain(prompt.len());
        let mut links = BTreeMap::new();
        let mut leaves = Vec::with_capacity(paths.len());
        for path in paths {
            if path.len() >= model.cache - prompt.len() {
                return Err(invalid("ILME path exceeds token budget"));
            }
            let mut current = root;
            for &token in path {
                if !model.allowed(token, current == root) {
                    return Err(invalid("ILME path contains a masked ID"));
                }
                current = *links.entry((current, token)).or_insert_with(|| {
                    parents.push(Some(current));
                    ids.push(token);
                    ids.len() - 1
                });
            }
            leaves.push(current);
        }
        let hidden = self.append(&ids, &[], &parents, false)?.hidden;
        let mut scores = vec![0.0; ids.len()];
        let mut ends = vec![0.0; ids.len()];
        for start in (root..ids.len()).step_by(16) {
            let raw = self.logits(&hidden.slice(start, (ids.len() - start).min(16)), false);
            for t in 0..raw.rows {
                let row = raw.row(t);
                let node = start + t;
                let valid = Normalizer::new(row, model, node == root, true)?;
                ends[node] = scores[node] + f64::from(valid.lp(row[model.tokens.eos as usize]));
                for (&(_, token), &next) in links.range((node, 0)..=(node, i32::MAX)) {
                    scores[next] = scores[node] + f64::from(valid.lp(row[token as usize]));
                }
            }
        }
        Ok(leaves.into_iter().map(|leaf| ends[leaf]).collect())
    }
}
