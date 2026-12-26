//! A turn owns its prefix. Tail-only graphs read that prefix without changing
//! its length, and an advancing graph publishes its new length only on success.
use super::*;
use bci_types::incremental::QWEN_MEMO_LIMIT;

type MemoKey = (Qwen35Format, bool, bool, Vec<String>);

struct Memo {
    scores: Vec<f64>,
    tokens: Vec<Vec<f32>>,
}

pub(super) struct Session {
    model: Arc<Model>,
    cache: PrefixCache,
    format: Option<Qwen35Format>,
    context: Vec<u32>,
    context_format: Option<Qwen35Format>,
    prior_len: usize,
    ids: Vec<u32>,
    log_probs: Vec<f32>,
    memo: HashMap<MemoKey, Memo>,
    valid: bool,
}

impl Session {
    pub(super) fn new(model: Arc<Model>) -> Result<Self> {
        let layout = if std::env::var_os("BCI_VULKAN_QWEN_COMPACT_CACHE").is_some_and(|v| v == "1")
        {
            CacheLayout::Compact
        } else if matches!(
            option_env!("BCI_VK_QWEN_COMPACT_STATE"),
            Some("1" | "ON" | "true")
        ) {
            CacheLayout::Dense
        } else {
            CacheLayout::Factors
        };
        Self::with_layout(model, layout)
    }

    pub(super) fn with_layout(model: Arc<Model>, layout: CacheLayout) -> Result<Self> {
        let cache = PrefixCache::new(&model.lock()?.ctx.gpu, &model.m, layout)?;
        Ok(Self {
            model,
            cache,
            format: None,
            context: Vec::new(),
            context_format: None,
            prior_len: 0,
            ids: Vec::new(),
            log_probs: Vec::new(),
            memo: HashMap::new(),
            valid: true,
        })
    }

    fn prior(&self, format: Qwen35Format, room: usize) -> &[u32] {
        if self.context_format == Some(format) {
            &self.context[self.context.len().saturating_sub(room)..]
        } else {
            &[]
        }
    }

    fn clear_prefix(&mut self) {
        self.ids.clear();
        self.log_probs.clear();
        self.memo.clear();
        self.format = None;
        self.prior_len = 0;
        self.valid = true;
    }

    fn prepare(&mut self, format: Qwen35Format, prior_len: usize, common: &[u32]) -> bool {
        // Empty candidates carry no evidence that a live prefix was edited.
        let rollback = !self.valid
            || self
                .format
                .is_some_and(|old| old != format || self.prior_len != prior_len)
            || (!common.is_empty() && !common.starts_with(&self.ids));
        if rollback {
            self.clear_prefix();
        }
        self.format = Some(format);
        self.prior_len = prior_len;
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
        self.clear_prefix();
        self.context.clear();
        self.context_format = None;
    }

    fn set_conversation_context(
        &mut self,
        previous: &[String],
        format: Qwen35Format,
    ) -> Result<()> {
        if previous.len() > 2 || previous.iter().any(|text| text.len() > 4096) {
            return Err(invalid("Invalid Qwen conversation history"));
        }
        self.reset_turn();
        self.context = self.model.tokenizer.conversation_tokens(previous, format);
        if !self.context.is_empty() {
            self.context_format = Some(format);
            self.prefill_prefix(&[], format)?;
        }
        Ok(())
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
        let mut prefix = self.safe(committed, format);
        if prefix.ids.len() > MAX_PREFIX as usize {
            return Err(invalid("Qwen prefix exceeds the token budget"));
        }
        let prior = self.prior(format, MAX_PREFIX as usize - prefix.ids.len());
        prefix.prepend(prior);
        let target = prefix.ids.len();
        self.prepare(format, prior.len(), &prefix.ids);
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
        self.score_incremental_with_punct(candidates, format, include_suffix, false, committed)
    }

    fn score_incremental_with_punct(
        &mut self,
        candidates: &[String],
        format: Qwen35Format,
        include_suffix: bool,
        allow_question: bool,
        committed: Option<&[String]>,
    ) -> Result<Qwen35IncrementalRun> {
        // In particular, a memo hit must not mask VK_ERROR_DEVICE_LOST.
        let model = Arc::clone(&self.model);
        let mut engine = model.lock()?;
        let punct = include_suffix && allow_question && format != Qwen35Format::RawLower;
        let mut sequences = model.sequences(candidates, format, include_suffix)?;
        if punct {
            for i in 0..candidates.len() {
                let alternate = model.tokenizer.question(&sequences[i], format);
                sequences.push(alternate);
            }
        }
        // Use one retained history for all paths, including both suffixes.
        let longest = sequences.iter().map(|s| s.ids.len()).max().unwrap_or(0);
        let room = (MAX_PREFIX as usize + 1)
            .checked_sub(longest)
            .ok_or_else(|| invalid("Qwen context exceeds 257 tokens"))?;
        let prior = self.prior(format, room);
        let prior_len = prior.len();
        for seq in &mut sequences {
            seq.prepend(prior);
        }
        let slots = sequences.len();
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
            rolled_back: self.prepare(format, prior_len, common),
            ..Default::default()
        };
        let length = self.ids.len();
        let mut target = length;
        if !scored.is_empty() {
            run.cache_hit_tokens = length as u32;
            if let Some(words) = committed {
                let mut prefix = self.safe(words, format);
                prefix.prepend(self.prior(format, prior_len));
                // Compare even the final shared token. It can veto a commit
                // although it has no transformer node of its own.
                let check = common.len().min(prefix.ids.len());
                let limit = check.min(shortest - 1).min(MAX_PREFIX as usize);
                if limit > length && common.starts_with(&prefix.ids[..check]) {
                    target = limit;
                }
            }
        }
        let key = (format, include_suffix, punct, candidates.to_vec());
        if target == length {
            if let Some(saved) = self.memo.get(&key) {
                run.tokens.clone_from(&saved.tokens);
                run.scores.clone_from(&saved.scores);
                run.memo_hit = true;
                return Ok(run);
            }
        }
        run.tokens.resize_with(slots, Vec::new);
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
        if punct {
            let n = candidates.len();
            for i in 0..n {
                if run.scores[i + n] > run.scores[i] {
                    run.scores.swap(i, i + n);
                    run.tokens.swap(i, i + n);
                }
            }
            run.scores.truncate(n);
            run.tokens.truncate(n);
        }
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
