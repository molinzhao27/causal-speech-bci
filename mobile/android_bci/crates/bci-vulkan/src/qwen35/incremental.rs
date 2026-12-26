//! A turn owns its prefix. Tail-only graphs read that prefix without changing
//! its length, and an advancing graph publishes its new length only on success.
use super::*;
use bci_types::incremental::QWEN_MEMO_LIMIT;

type MemoKey = (Qwen35Format, bool, Vec<String>);

struct Memo {
    scores: Vec<f64>,
    tokens: Vec<Vec<f32>>,
}

pub(super) struct Session {
    model: Arc<Model>,
    cache: PrefixCache,
    format: Option<Qwen35Format>,
    ids: Vec<u32>,
    log_probs: Vec<f32>,
    memo: HashMap<MemoKey, Memo>,
    valid: bool,
}

impl Session {
    pub(super) fn new(model: Arc<Model>) -> Result<Self> {
        let compact = matches!(
            option_env!("BCI_VK_QWEN_COMPACT_STATE"),
            Some("1" | "ON" | "true")
        );
        Self::with_layout(model, compact)
    }

    pub(super) fn with_layout(model: Arc<Model>, compact: bool) -> Result<Self> {
        let cache = PrefixCache::new(&model.lock()?.ctx.gpu, &model.m, compact)?;
        Ok(Self {
            model,
            cache,
            format: None,
            ids: Vec::new(),
            log_probs: Vec::new(),
            memo: HashMap::new(),
            valid: true,
        })
    }

    fn prepare(&mut self, format: Qwen35Format, common: &[u32]) -> bool {
        // Empty candidates carry no evidence that a live prefix was edited.
        let rollback = !self.valid
            || self.format.is_some_and(|old| old != format)
            || (!common.is_empty() && !common.starts_with(&self.ids));
        if rollback {
            self.reset_turn();
        }
        self.format = Some(format);
        rollback
    }

    fn safe(&self, words: &[String], format: Qwen35Format) -> Sequence {
        // Keep one word of slack for a BPE merge at the moving boundary.
        let body = words[..words.len().saturating_sub(1)].join(" ");
        self.model.tokenizer.sequence(&body, format, false)
    }

    fn execute(
        &mut self,
        engine: &mut Engine,
        scored: &[Sequence],
        target: usize,
        prefill: bool,
        indices: &[usize],
        run: &mut Qwen35IncrementalRun,
    ) -> Result<()> {
        let length = self.ids.len();
        let trie = Trie::build(scored, self.model.m.vocabulary, true, length, prefill)?;
        if target < length || target > MAX_PREFIX as usize || target - length > trie.nodes.len() {
            return Err(invalid("Invalid Qwen advance"));
        }
        run.nodes = trie.nodes.len() as u32;
        run.rows = trie.gather.len() as u32;
        run.advanced_tokens = (target - length) as u32;
        if target > length {
            // Even a failed wait may have already appended one layer of KV.
            // Leave that state inaccessible until every layer has completed.
            self.valid = false;
        }
        let (lp, elapsed) = engine.execute(
            &self.model.m,
            &trie,
            Some(&mut self.cache),
            length as u32,
            run.advanced_tokens,
        )?;
        run.gpu_ms = elapsed;
        for (&index, path) in indices.iter().zip(&trie.paths) {
            let terms = &mut run.tokens[index];
            terms.extend_from_slice(&self.log_probs);
            terms.extend(path.iter().map(|&edge| lp[edge]));
        }
        if target > length {
            let first = &scored[0];
            let old = length.max(first.start);
            if target < old || target > first.ids.len() || target - old > trie.paths[0].len() {
                return Err(backend("Incomplete Qwen prefix likelihood"));
            }
            self.ids.extend_from_slice(&first.ids[length..target]);
            self.log_probs
                .extend(trie.paths[0][..target - old].iter().map(|&edge| lp[edge]));
            self.valid = true;
        }
        Ok(())
    }
}

impl Qwen35IncrementalSession for Session {
    fn reset_turn(&mut self) {
        self.ids.clear();
        self.log_probs.clear();
        self.memo.clear();
        self.format = None;
        self.valid = true;
    }

    fn cached_token_count(&self) -> u32 {
        if self.valid {
            self.ids.len() as u32
        } else {
            0
        }
    }

    fn prefill_prefix(&mut self, committed: &[String], format: Qwen35Format) -> Result<()> {
        let model = Arc::clone(&self.model);
        let mut engine = model.lock()?;
        let prefix = self.safe(committed, format);
        let target = prefix.ids.len();
        if target > MAX_PREFIX as usize {
            return Err(invalid("Qwen prefix exceeds the token budget"));
        }
        self.prepare(format, &prefix.ids);
        if target > self.ids.len() {
            self.execute(
                &mut engine,
                &[prefix],
                target,
                true,
                &[],
                &mut Qwen35IncrementalRun::default(),
            )?;
        }
        Ok(())
    }

    fn score_incremental(
        &mut self,
        candidates: &[String],
        format: Qwen35Format,
        include_suffix: bool,
        committed: Option<&[String]>,
    ) -> Result<Qwen35IncrementalRun> {
        // In particular, a memo hit must not mask VK_ERROR_DEVICE_LOST.
        let model = Arc::clone(&self.model);
        let mut engine = model.lock()?;
        let sequences = self.model.sequences(candidates, format, include_suffix)?;
        let (indices, scored): (Vec<_>, Vec<_>) = sequences
            .into_iter()
            .enumerate()
            .filter(|(_, s)| s.ids.len() > s.start)
            .unzip();
        let mut common = scored.first().map_or(&[][..], |s| &s.ids[..]);
        let mut shortest = common.len();
        for seq in scored.iter().skip(1) {
            shortest = shortest.min(seq.ids.len());
            let matching = common
                .iter()
                .zip(&seq.ids)
                .take_while(|(a, b)| a == b)
                .count();
            common = &common[..matching];
        }
        let mut run = Qwen35IncrementalRun {
            rolled_back: self.prepare(format, common),
            ..Default::default()
        };
        let length = self.ids.len();
        let mut target = length;
        if !scored.is_empty() {
            run.cache_hit_tokens = length as u32;
            if let Some(words) = committed {
                let prefix = self.safe(words, format);
                // Compare even the final shared token. It can veto a commit
                // although it has no transformer node of its own.
                let check = common.len().min(prefix.ids.len());
                let limit = check.min(shortest - 1).min(MAX_PREFIX as usize);
                if limit > length && common.starts_with(&prefix.ids[..check]) {
                    target = limit;
                }
            }
        }
        let key = (format, include_suffix, candidates.to_vec());
        if target == length {
            if let Some(saved) = self.memo.get(&key) {
                run.tokens.clone_from(&saved.tokens);
                run.scores.clone_from(&saved.scores);
                run.memo_hit = true;
                return Ok(run);
            }
        }
        run.tokens.resize_with(candidates.len(), Vec::new);
        if !scored.is_empty() {
            self.execute(&mut engine, &scored, target, false, &indices, &mut run)?;
        }
        run.scores = run
            .tokens
            .iter()
            .map(|terms| {
                if terms.is_empty() {
                    -50.0
                } else {
                    terms.iter().copied().map(f64::from).sum()
                }
            })
            .collect();
        if self.memo.len() >= QWEN_MEMO_LIMIT && !self.memo.contains_key(&key) {
            self.memo.clear();
        }
        self.memo.insert(
            key,
            Memo {
                scores: run.scores.clone(),
                tokens: run.tokens.clone(),
            },
        );
        Ok(run)
    }
}
