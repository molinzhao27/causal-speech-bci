# Reaching 2% final WER after beam search and rescoring

**The target is at most 93 word edits in 4,675 words on T15 BIT-val.** That is 1.99% WER. At 94 edits the WER is 2.01%. Count one final transcript per trial after the entire decoding pipeline. Score all 713 trials, including empty outputs and failures.

For this accuracy experiment, restart at turn end from the prompt and allow the entire provisional transcript to change. Use the whole recording, bidirectional passes, independent neural models, step-synchronous multi-model beam search, external language models (LMs), unsupervised session adaptation, phoneme-anchored span repair and minimum Bayes risk (MBR) decisions. Optimize accuracy first. Report live WER, revision burden, latency, memory and device feasibility separately. The final result may use future context relative to the live display.

**Start with Beam-32 plus padded Pass-2 Beam-8 and Qwen3.5-2B W8.** Replaying these saved candidates with word-edit MBR gives **165 edits (3.53%)**, leaving **72 net corrections** to reach the target. Execute in four strict phases: (0) zero-training multi-teacher scoring, step-synchronous logit ensembling, normalized CTC features and surprisal-gated cross-family LM rescoring; (1) prompt-disjoint out-of-fold regularized calibration; (2) genuinely orthogonal acoustic generators (standalone non-Whisper Phoneme-CTC + open-vocab-rehearsed, 2,560-position Whisper-Medium.en) and phoneme-anchored span repair; and (3) zero-label block adaptation on the post-hiatus tail (`days 39–44`). Distillation into the streaming student follows only once the unrestricted system works.

## A stronger baseline from the saved validation scores

The [Wave 4 ledger][ledger] at `bf6c66ef` contains W8/Q8 neural outputs for 713 cued trials with known turn boundaries across 41 validation days. No new weights were trained. The appendix reproduces these exploratory comparisons.

`Ck` is a fresh causal search of width `k`. `F8` is a bidirectional pass with the same 24 zero bins as the causal flush. `P8` and `P16` omit the padding. All rows use the same Qwen 2B W8 period scores. Maximum a posteriori (MAP) decoding selects the highest combined score. Word-edit MBR picks the text with the lowest expected edit distance to the other candidates under the model's posterior, breaking ties by higher MAP score then list order. The oracle uses the reference to pick the lowest-edit available text, which is only possible in analysis.

| Final candidate pool and rule | Edits | WER | Pool oracle edits | Selection regret |
| --- | ---: | ---: | ---: | ---: |
| [Archived C16 + F8][wave], parity cross-fitted MAP | 175 | 3.74% | 79 | 96 |
| C32 + F8, transferred C16 + F8 blend weights | 169 | 3.61% | 67 | 102 |
| C32 + F8, parity cross-fitted MAP | 167 | 3.57% | 67 | 100 |
| C32 + F8, same scores with word-edit MBR at temperature 1 | **165** | **3.53%** | **67** | **98** |
| All seven saved beams (`C3..C32, F8, P8, P16`), parity cross-fitted MAP / MBR | 182 / 178 | 3.89% / 3.81% | 61 | 121 / 117 |

The replay matched all 713 original C16 + F8 choices. For each pool, choose the causal/Pass-2 blend on the opposite validation-ID parity. C32 + F8 selected 25% Pass-2 on both folds and on every leave-one-recording-day-out fit. The matched MAP change saved 17 edits and cost nine, helping 11 trials and hurting seven. Its paired 95% day-bootstrap interval for WER change was −0.52 to +0.12 percentage points. MBR saved another two net edits. These small gains remain uncertain on repeatedly used validation data.

### Exact error anatomy of the 165 baseline edits (`C32 + F8` MBR)

Across the 713 validation trials, `603` sentences (`84.6%`) are already exact. The `165` MBR edits (`146` substitutions, `17` deletions, `2` insertions) concentrate on `110` error trials (`61` trials / `71` edits with `oracle == 0`, pure ranking regret; `49` trials / `94` MBR edits / `67` oracle edits with a coverage gap) and split into clear, actionable strata:

| Stratum (`C32 + F8` MBR, `T = 1`) | Trials | Words (`%`) | `C32` top-1 | MBR edits (`WER`) | Oracle (`WER`) | Regret | Primary implication |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **All BIT-val** | 713 | 4,675 (`100.0%`) | 260 | **165** (`3.53%`) | **67** (`1.43%`) | **98** | `54` reference words absent from all candidates across `41` trials. |
| **Era 1: `days 0–33`** | 535 | 3,486 (`74.6%`) | 176 | 115 (`3.30%`) | 46 (`1.32%`) | 69 | Contains Harvard sentences, rare proper nouns and random word lists. |
| **Era 2: `days 34–38`** | 94 | 623 (`13.3%`) | 19 | **11** (`1.77%`) | 4 (`0.64%`) | 7 | Already below the `2.0%` target on clean conversational prompts. |
| **Era 3: `days 39–44` (post-hiatus)** | 84 | 566 (`12.1%`) | 65 | **39** (`6.89%`) | **17** (`3.00%`) | **22** | **23.6% of all errors on 12.1% of words** (`Day 41` `16.67%`, `Day 39` `14.63%`, `Day 43` `10.75%`). |
| **High-surprisal (`NLL/w > 8.5`)**¹ | 91 | 413 (`8.8%`) | 78 | **53** (`12.83%`) | **22** (`5.33%`) | **31** | **32.1% of all errors on 8.8% of words.** Includes B2T'25 random word lists where uniform Qwen + MBR *worsened* `Day 13` (`15 -> 17`) and `Day 21` (`3 -> 4`, `oracle = 0`). |
| **Long recordings (`bins > 1,500`)** | 34 | 328 (`7.0%`) | 13 | 10 (`3.05%`) | 4 (`1.22%`) | 6 | Not a bottleneck on 2,556-bin SIRLOIN, but offline `FettuccineWhisper` compresses all 34 to 1,500 bins unless extended. |
| **Orthographic / zero-phonetic floor**² | 10 | — | — | **12** (`0.26%`) | 3 | 9 | Near-irreducible spelling/apostrophe/compound conventions (`ash trays`, `thunder storm`, `busses`, `favourite`, `its`, `friend's`, `kid's`, `past/passed`, `threw/through`). |

¹ Observable with zero reference access: `-log P_Qwen2B_W8(C32_top1) / word_count > 8.5`.
² Strict surface-form normalization in [`textmetrics.py`][metrics] preserves spaces, apostrophes and exact prompt spellings. These `~12` edits consume `~13%` of the `93`-edit budget before any genuine acoustic error is counted.

### Where the remaining 72 corrections have to come from

The `20,022` distinct trial-text pairs in `C32 + F8` expose three structural constraints:

- **Ranking vs. pool bloat.** Of `165` MBR edits, `98` could disappear with perfect selection among the same candidates. The oracle after retaining the first `1, 2, 3, 4, 8` or `16` MAP-ranked texts is respectively `167, 114, 99, 90, 81` and `69` edits — a second expert seeing only the top three cannot reach the target. Crucially, blindly dumping more beams into a post-hoc union **inflates selection regret faster than it lowers oracle** (adding all 7 saved beams lowers oracle `67 -> 61` while worsening MAP `167 -> 182` and MBR `165 -> 178`).
- **Coverage & the confusion-network ceiling.** Even perfect selection leaves `67` edits. In `41` trials, `54` reference word occurrences have no matching word anywhere in that trial's pool. Only **8 trials (`9` oracle edits)** have every reference word present somewhere across other candidates in `C32 + F8` (`7` scattered-word trials plus `1` insertion). Pure word-level recombination cannot close the coverage gap; genuinely orthogonal acoustic models and phoneme-anchored generation must supply missing words.
- **Drift & regime mismatch.** `Days 39–44` (`39` edits) and high-surprisal word-list prompts (`Day 13/21`) fail for opposite reasons: late sessions suffer within-day neural block drift between training and validation blocks, whereas word-list prompts suffer from Whisper's internal decoder grammar and Qwen's uniform `0.60` sentence prior overriding valid acoustic decodes.

Track `final edits = pool oracle edits + selection regret` on every system's own pool. A realistic target split for `<= 93` edits is **`<= 35–40` oracle edits + `<= 53–58` regret edits** (explicitly reserving `~10–12` edits for the orthographic floor). Report milestone progress at **`<= 140` edits (`< 3.0%`)**, **`<= 116` edits (`< 2.5%`)**, and **`<= 93` edits (`<= 1.99%`)**. Because `4,675` words have a recording-day bootstrap half-width of `~16–25` edits (`0.35–0.55 pp`), enforce strict out-of-fold and seen-vs-unseen validation hygiene throughout.

## 1. Test neural rescoring, generation and step-synchronous ensembling

Use the [4.56% greedy Frontier Small.en checkpoint][baseline] first. A higher standalone WER can still be useful if the model corrects errors the other decoders share. For each neural expert run the following comparisons on identical trials.

| Run | Proposals | Scoring / decoding change | Question |
| --- | --- | --- | --- |
| A | `C32 + F8` | Frozen Qwen 2B MAP and MBR | Can the native replay match the ledger? |
| B | Same as A | Add teacher forced scores | Does the teacher recognize better completions? |
| C | A plus teacher Beam-32 | Same scoring rule as A, applied to all paths | What does post-hoc coverage alone buy or cost? |
| D | Same as C | Same scoring rule as B | Do new proposals and teacher scores help together? |
| **E** | **Step-synchronous logit-ensemble Beam-32** | **Pool allowed-vocab step log-probs across `SIRLOIN C`, `SIRLOIN F` and teacher(s) *during* beam expansion** | **Does token-level fusion recover rare multi-BPE words before pruning without inflating N-best regret?** |

Freeze scoring parameters within A/C and B/D. Fit additional teacher coefficients on training folds as described in Section 3. Calculate oracle changes, net fixes and regressions, and results on trials with novel winning texts. Repeat B–E with `Medium.en`, then combine both teachers and ablate each in turn. Compare against widening the original model to Beam-64 and Beam-128 at measured decoder cost. Re-run each width independently because beam outputs need not be nested.

### Required scoring & decoding invariants (codebase parity fixes)

- **Shared allowed-vocab simplex (prevent `<|nocaptions|>` leakage):** [`FettuccineWhisper`][model] currently exposes only `greedy()` and full-vocab (`51,864`) training `loss()`, which leaks probability mass to `<|nocaptions|>` (`50361`), timestamps and suppressed tokens. Generalize [`ProjectedDecoder`][ood] around `FettuccineWhisper.encode` and `_decoder_hidden` so offline beam search and forced scoring use the **exact allowed-vocab `log_softmax`** (`<= eos_token_id`, masking `suppress_tokens` and step-0 `begin_suppress_tokens`), cached encoder cross-attention KV, and `max_tokens = 48` (matching Wave 4 rather than the trainer's `96` default). Test beam-1 against `greedy()` under identical constraints and verify raw path scores including EOS before any score renormalization.
- **Step-synchronous BPE logit ensembling (Run E):** Because `SIRLOIN`, `Small.en`, and `Medium.en` share the exact `51,864`-token `.en` vocabulary and prompt `[50257, 50362]`, pool per-step allowed-vocab log-probabilities (`sum_m w_m log P_m(y_t | y_<t, X) - gamma_step log P_bg(y_t | y_<t)`) across `ProjectedDecoder` instances during beam expansion (adapting the pooling contract in [`logit_ensemble.py`][ens] to Whisper). Rare multi-BPE words (`rap-proche-ment`, `pas-qua-le`, `wil-kin-son`, `craigs-list`) reinforce at syllable 1 before pruning, avoiding the distractor explosion seen in the 7-beam union.
- **Separate offline background coefficient (`gamma_T`):** Passing `64` zero bins into static-1,500 `FettuccineWhisper.encode([zeros], day_ids=[0])` applies `day_input` bias on bins `0..63` and pads into `1,500` unmasked encoder frames (unlike SIRLOIN's masked `4 sinks + 64 = 68`-frame silence state), and offline teachers were never trained on empty crops. Fit a separate offline teacher background coefficient `gamma_T` (allowing `gamma_T = 0`) rather than sharing SIRLOIN's `0.22 × bg_SIRLOIN`.
- **Exact path deduplication & text pooling:** Within a compatible tokenizer, deduplicate identical token paths across sources, force-score every path in each view, combine the path scores linearly (`0.75 C + 0.25 F + w_T T`), then pool alternate tokenizations of each normalized text with log-sum-exp, preserving the highest-scoring path's silence-background term. For incompatible vocabularies (e.g., multilingual `Large-v3` or Phoneme-CTC), retokenize each complete text, verify text round-trips, and combine at text level. Never use a native beam's length-normalized search score as a forced log likelihood.
- **Wave-4 control parity first:** Reproduce [Wave 4][wave] exactly (`0.75 C + 0.25 F`, text log-sum-exp, `-0.22 × bg + 0.60 × Qwen - word_count`, fixed prompt, period suffix and first-occurrence tie-break) before adding any new teacher term. Keep long trials (`> 1,500` bins) and log any compression or fallback explicitly.

## 2. Train larger and genuinely orthogonal neural decoders

Two independent failure modes explain most acoustic coverage errors: (a) T15's `3,744`-word closed-vocabulary bias + `1,500`-bin compression in offline Whisper, and (b) Whisper's frozen autoregressive English decoder grammar suppressing B2T'25 word lists (`Day 13/21`) and collapsing rare proper nouns (`unseen_0` = `311` words, `36.0%` speech-only WER). Attack both directly in parallel.

### Track 2A — Larger Whisper decoder (`Whisper-Medium.en`, plus optional `Large-v3`)

Restore `t15_all45_small_frontier_s42/run.json`, the checkpoint, matching `backbone/` and verified All-45 alignment files (`t15_all45_gru_align.npz`) from the remote archive documented in [`PAPER1_COMPARISON_TABLE.md`][archive] (locally `results/paper1/t15_all45_small_frontier_s42/` contains only `summary.json`). The [trainer][teacher] defaults to Base.en and 300 epochs; use the archived Small recipe as the control in a fresh output directory, with four explicit scale-up adjustments:

1. **Match adapter capacity & control LoRA overfitting:** Medium (`d_model = 1024`, 24 layers) has `2.67×` Small's LoRA parameters at `--lora-rank 16` (`3.15M` vs `1.18M`), and keeping `--adapter-widths 768,384,192,96` forces a `768 -> 1024` projection bottleneck before the encoder and `aux_ctc`. Run `--hf-model openai/whisper-medium.en --val-only --all-days --dataset-preset t15 --seed 42 --day-input-mode shift_scale_ortho --aux-ctc-type phoneme41`, scaling widths to `1024,512,256,128` (or ablating `768,384,192,96` vs `1024,512,256,128`) and tightening LoRA regularization (dropout / lower LoRA LR or shorter fixed cosine horizon) because Small peaked at `best_epoch = 519` of `800` and fixed-epoch `800` `LAST.pt["ema"]` can drift on larger encoders.
2. **Eliminate `1,500`-bin compression on long trials:** Stock `FettuccineWhisper.adapter_features` warps `34` validation and `296` training trials (`> 1,500` bins) down to `1,500` via `F.adaptive_avg_pool1d`. Extend `embed_positions` analytically to `2,560` using `whisper_sinusoids` (reusing [`CausalFettuccineWhisper._extend_encoder_positions`][causal]) so long recordings keep exact `50 Hz` neural timing, and report paired changes on the `34` long validation trials separately.
3. **Preserve open-vocabulary generalization (rehearsal + stem + soup):** Stock `train_fettuccine_whisper.py` has no clean-audio rehearsal and retains the double-GELU Dirac stem (`GELU(GELU(adapter(x)))`). To prevent Medium from memorizing T15's `3,744` training word types at the expense of the `311` `unseen_0` words, test a `single_gelu` + clean-audio-rehearsed variant (or a dual-mask causal/bidirectional `SIRLOIN-Medium.en` with 3-seed weight soup, building on [CORAL][coral]'s `109`-edit Beam-8 oracle vs [soup3][endpoint]'s `125`).
4. **Clean EMA export & optional `Large-v3` ceiling check:** Compare fixed-budget snapshots using `LAST.pt["ema"]` (explicitly re-exported under key `"model"` with `manifest`, `architecture`, `in_channels` and `hf_model`, because `fd.load_teacher()` loads `checkpoint["model"]`) and keep validation-selected `BEST.pt` separate. If `Medium.en` lowers final WER, optionally test `openai/whisper-large-v3` (`32L × 1280D`) as an offline scorer/generator (requiring multilingual `WhisperTokenizerFast(language="en", task="transcribe")`, `eos = 50257`, and text-level pooling). If `Medium.en` helps only as a scorer, skip its generation pass; if it only improves coverage, keep its unique proposals.

### Track 2B — Primary non-Whisper acoustic generator: standalone Phoneme-CTC ensemble

Elevate a standalone, non-autoregressive `--all-days` **`41`-phoneme CTC encoder family** (reusing [`train_stage1_ctc.py`][ctc_train] for a RoPE-ViT / Conformer and a 5-layer GRU with `shift_scale_ortho` day alignment) from a fallback to a **primary parallel track**:

- **Zero sentence-grammar hallucination:** Unlike Whisper's frozen decoder, frame-level Phoneme-CTC has no English sentence prior to corrupt random 5-word B2T'25 lists (`Day 13/21`) or snap OOV names (`pasquale`, `wilkinson`, `craigslist`, `garland`) to frequent BPE neighbors.
- **Dual utility:** Supplies (1) far cleaner `41`-phoneme frame posteriors than Whisper's Layer-0 pre-encoder `aux_ctc` for sequence scoring and candidate span alignment, and (2) genuinely orthogonal lexicon + unigram/n-gram WFST / prefix-beam proposals.

## 3. Learn which evidence to trust on competing transcripts

The `C32 + F8` list contains `98` MBR regret edits (`100` MAP regret edits); an oracle choosing only between first and second place would save `53` of them. Train the calibrator strictly on honest out-of-fold near-misses without leaking validation prompts.

1. **Build honest, prompt-disjoint calibration lists (prevent `81 / 713` duplicate-prompt leakage).**
   - **Critical audit finding:** `81` of `713` BIT-val sentences (`11.4%`, including 100% of Days 41 and 42) appear verbatim in the `8,072` `/train` transcripts, and duplicate prompts also recur *across different days* inside `/train`.
   - Rather than training `3K` separate full neural decoders, build a **prompt-hash-disjoint `85/15` within-day calibration split** on `/train` (grouping every occurrence of the same normalized transcript into the same partition while keeping training examples for all 45 day maps). Fit calibration generators on the 85% partition (or, for archived full-train checkpoints, generate out-of-fold-like confusion lists using `noisy_train` perturbation rollouts from [`train_sirloin_mwer.py`][mwer] matched to validation score margins) and fit feature scaling and ranker weights **only** on the held-out 15% calibration lists.
   - Always report BIT-val results stratified into **`seen_in_train` (`81` trials)** vs **`unseen_sentences` (`632` trials)** so any memorization gain is immediately exposed.
2. **Score neural support separately from fluency — with exact CTC taps, `SIL = 40` and blank subtraction.**
   - Cache causal (`C`), padded-bidirectional (`F`), offline `Small.en`, `Medium.en`, and standalone `Phoneme-CTC` log likelihoods, their silence-conditioned counterparts (each with its own background coefficient), word and token counts, proposal ranks and cross-model agreement.
   - **Exact CTC feature contract (fixes prior negative CTC results in `diag_sirloin_v3.py`):**
     - Tap `SIRLOIN` Layer-12 `ctc_head` (`enc.last_hidden_state[:, 4:]` with `4` prefix sinks stripped, `28` chars, `BLANK = 0`), **`SIRLOIN` Layer-6 `inter_ctc_head`** (`enc.inter_hidden`, `41` phonemes, sinks already stripped — strictly preferred over Layer-0 `phoneme_ctc_head` on `enc.adapter_out`), offline teacher `aux_ctc` (`adapter_features[:, :min(len(raw_unflushed), 1500)]`), and standalone `Phoneme-CTC` posteriors.
     - Encode every phoneme target with `phoneme_ctc_encoder()` (`BLANK = 0`, **inter-word and utterance-final `SIL = 40`**).
     - For every CTC head, **subtract the trial's all-blank log-probability sum** $B = \sum_{t=1}^{T} \log p_t(\text{blank}=0)$ and normalize by target unit count (raw unnormalized $T$-frame CTC sums previously degraded WER at every nonzero weight).
   - **Candidate-only span masking & neural-conditioned similarity:** For near-tied texts, align the differing words using **CTC forced alignment of the competing candidate texts alone** (strictly forbidding `intervals["val"]` from alignment files, which used ground-truth references) and measure neural preference shift under span masking vs. same-length random masks. Add neural-text contrastive similarity (already supported in [`rescoring.py`][rescore]) or a lightweight frozen-encoder-to-LLM neural-conditioned rescorer to resolve phonetic minimal pairs (`pets/bats`, `gold/cold`, `swan/swine`) where text-only LMs are blind.
3. **Fix base-LM failure modes: surprisal gating, cross-family diversity and decontaminated adaptation.**
   - The [4B audit][q4] showed why scaling one general-purpose base LM stalled (`4B W8` scored `197` vs `2B W8` `175` on `UF8`, despite `+1.34` nats higher mean reference log-prob and winning on proper nouns like `persian gulf`, `trudeau`, `paramedic`, `barbecues`, `garland`, while an exploratory `75/25` `2B + 4B` blend reached `164` edits): stronger web priors penalize unusual/random B2T'25 prompts (`Day 13/21`) and share single-family orthographic biases (`ashtrays`, `favorite`).
   - **Observable surprisal-gated LM weighting (zero leakage):** Compute per-word LM surprisal `u = -log P_LM(y_ac1) / N_words` on the top-1 acoustic candidate. When `u` exceeds a training-fitted threshold (indicating an ungrammatical word list), smoothly anneal sentence-LM weight toward a **word-unigram prior** $\sum_w \log P_{\text{uni}}(w)$.
   - **Cross-family external LMs:** Combine independent base LM families on the exact same candidate lists — `Qwen3.5-2B W8` (plus `4B` / `9B` as separate features) alongside genuinely distinct families (e.g., `Llama-3.1-8B-Base`, `Gemma-2-9B-Base`, and the existing `OPT-6.7B` harness in [`rescoring.py`][rescore]) — and verify all combinations on held-out folds.
   - **Decontaminated speech-domain / MWER-LoRA LM:** Any speech-domain LM or discriminative MWER/DPO LoRA on `2B` must be **4-gram decontaminated against BIT-val and BIT-test** (never trained on `/train`'s `81` BIT-val-overlapping prompts) and evaluated separately on the `632` unseen validation sentences.
4. **Fit a low-DOF regularized listwise scorer and calibrated MBR.**
   - Reuse `ScoreCache`, `Selector`, and `mbr_risk` from [`rescoring.py`][rescore] and `discriminative_loss` from [`train_sirloin_mwer.py`][mwer].
   - Parameterize the ranker as a **low-DOF (`<= 12` parameters) linear correction `w = w_0 + delta_w`** anchored to the frozen Wave-4 MAP weights with strong L2 shrinkage on `delta_w` plus a KL penalty toward the baseline posterior. Minimize expected word edits minus the list minimum; ablate extra weight on close rank-1/rank-2 disagreements separately. Compare MAP and [word-edit MBR][ood] on the calibrated posterior, tuning temperature `tau` and top-`K` truncation (`K in {8, 16, 32, all}`) strictly on training folds.
5. **Prevent scoring shortcuts.**
   - Store opaque candidate keys, randomize list order and exclude validation IDs, reference indices, edit counts and oracle indicators from features. The [ledger][ledger] deliberately stores the reference at text index zero — never expose that index to a learned ranker or insert a reference into an evaluation list. Keep [`train_sirloin_mwer.py`][mwer]'s reference-augmented training list construction strictly separated from inference/calibration candidate construction.

## 4. Generate missing words and close post-hiatus block drift

Run these two coverage tracks alongside ranking. Treat the `54` missing word occurrences strictly as an aggregate diagnostic; generate every candidate without knowing which evaluation trials are wrong.

1. **Diverse multi-model & step-synchronous beam proposals:** Add padded bidirectional `F32`, independent offline teacher beams (`Small.en`, `Medium.en`), step-synchronous logit-ensemble beams (Run E), and [CORAL][coral] (whose Beam-8 oracle was `109` edits vs [soup3][endpoint]'s `125` despite higher top-1 WER). Measure incremental oracle gain over `C32 + F8` and final WER after full rescoring, removing any generator that inflates regret without net WER gain.
2. **41-phoneme CTC prefix / WFST search + Phoneme-Anchored Constrained Span GER:**
   - Note that [`ctc_lm_decoder.py`][ctc_dec] currently supports `char28` only; build a **`41`-phoneme CTC prefix / WFST lexicon decoder** (with G2P pronunciation trie and open-vocabulary phone-to-grapheme fallback) driven by Track 2B's standalone Phoneme-CTC posteriors (and SIRLOIN L6 `inter_ctc_head`).
   - Trigger localized span repair ONLY when N-best word entropy is high or Phoneme-CTC frame posteriors disagree with the top candidate's G2P span (e.g., `biswell` + `/P AE S K W AA L/` -> `pasquale`; `urology` + `/Z UW AA L AH JH IY/` -> `zoology`; `bracelets` + `/K R EY G Z L IH S T/` -> `craigslist`). Propose `5–10` pronunciation-consistent span repairs via G2P trie + constrained LLM conditioned on `(left context, Phoneme-CTC top-K phone sequences, competing span words, right context)`, splice into the unchanged context, and **accept a synthesized sentence only if it wins under full multi-view neural + Phoneme-CTC + LM forced scoring**. Keep the original hypothesis in competition, run a text-only suggestion control without phoneme conditioning, and count new substitutions introduced on previously exact trials.
3. **Scoped confusion-network (CN/ROVER) diagnostic:** Because only `8` trials (`9` oracle edits) in `C32 + F8` have all missing reference words already scattered across other candidates, treat word-level CN recombination as a secondary diagnostic rather than a primary coverage engine. Force-score every recombined hypothesis against all neural views and keep leave-one-generator-out ablations so high-volume generators cannot mask regressions.
4. **Unsupervised test-time block adaptation on `days 39–44` (`39` edits = `23.6%` of total errors):**
   - Validation trials reside in the final recording block of each session (`blk 3–12`), hours after the `/train` blocks that fitted static `day_input` (`Day 41` has only `59` train trials and large block shift, driving `16.67%` WER).
   - Apply strictly **zero-label** unsupervised adaptation using existing primitives: target-block shrinkage moment matching (`InputRecalibration.match_moments` in [`fettuccine_whisper.py`][model]), turn-gated online scaling ([`causal_online_scaler.py`][scaler]), and confidence-gated unsupervised `ortho4x128` pseudo-label self-training ([`unsupervised_lie_recal.py`][unsup]) using the frozen multi-model ensemble's high-confidence turns. Report **causal past-turn-only** adaptation and **offline unlabeled target-block** adaptation in separate, explicitly labeled rows.

## 5. Phased execution, promotion gates and final verification

Use `--val-only` for all experiments. Keep `BIT-test` strictly locked. Freeze all scorer weights, thresholds and generator selections using training-fold criteria before scoring `BIT-val`, and cap repeated looks at `BIT-val` via four sequential phases:

| Phase | Scope (zero hardware assumptions) | Milestone gate (BIT-val) | Promotion rule |
| --- | --- | --- | --- |
| **Phase 0** | Shared `ProjectedDecoder` offline scorer; Runs A–E with existing `Small.en` + `CORAL` + `F32`; blank-subtracted L12/L6 CTC; surprisal-gated `Qwen3.5` + cross-family base LMs | **`<= 140` edits (`< 3.0%`)** | Keep only additions that beat `165` on both parity folds and on the `632` unseen sentences. |
| **Phase 1** | Prompt-hash-disjoint `85/15` `/train` calibration split; `<= 12`-DOF L2/KL-regularized listwise ranker + calibrated MBR | Verify zero calibration overfit vs Phase 0 | Frozen on training fold before a single BIT-val pass; no manual tuning on BIT-val. |
| **Phase 2** | Track 2B standalone `Phoneme-CTC` + 41-phoneme prefix/WFST + Phoneme-Anchored Span GER; Track 2A `2,560`-pos rehearsed `Medium.en` (and optional `Large-v3`) | **`<= 116` edits (`< 2.5%`)** | Each generator must pass leave-one-out removal with positive net gain on `unseen_sentences`. |
| **Phase 3** | Zero-label within-day block adaptation (`days 39–44`); full locked combination & ablation table | **`<= 93` edits (`<= 1.99%`)** | Report causal-online and offline-block adaptation separately; verify `days 39–44` and `days 0–38` both improve or hold. |

### Reporting & downstream mobile parity

- Compare against both `175` (`C16 + F8` MAP) and `165` (`C32 + F8` MBR) using paired edit differences, trials improved/worsened, exact McNemar `p` and 95% recording-day bootstrap intervals. Break down every milestone row by substitutions/deletions/insertions, `unseen_0` / `rare_1_4` / `common`, `seen_in_train (81)` vs `unseen_sentences (632)`, `days 0–33` / `34–38` / `39–44`, `> 1,500`-bin recordings, high-surprisal prompts, pool oracle, selection regret and missing-word count. Split gains into coverage (admitting a new winner) vs. ranking (changing winner on an unchanged pool).
- Start offline in Python before touching mobile code. Before claiming on-device parity, lift three exact Rust constraints: [`turn_rescorer.rs:146`][rust] (`c.beam` currently restricts to `8 | 16`, blocking `C32`), [`turn_rescorer.rs:195`][rust] (`pass2_union_beam` currently restricts to `0 | 8 | 16`, blocking `F32` and currently running unpadded rather than 24-bin padded), and [`union.rs:36`][union] (currently pools tokenizations *within* each beam before linear view blending, which shifted `175 -> 177` edits on archived scores, and hardcodes `max_tokens = 48`). Match path scores, EOS, padding, text pooling and selected sentences bit-for-bit against Python before measuring mobile latency.
- Measure live erasure, revisions to previously displayed words, p50/p95 turn-end delay, peak memory and real-device speed separately. Preserve all wake, silence and passive-listening checks. Cued final WER, provisional live WER and autonomous conversational WER belong in separate rows. Compress or distill the winning system only after measuring its unrestricted final accuracy.

## Appendix. Replay the validation ledger

Run from the repository root with Python 3.10+ and NumPy. The script reads the saved rounded scores and never invokes a model. For the 7-beam diagnostic, unpadded `P8`/`P16` paths are checked both under the 2-view `C/F` formula and with their native unpadded `f["P"][p]` scores. The MBR selector matches [`eval_ood_rerank_ilme_mbr.py:345`][ood] with a deterministic `-score` tie-breaker. The bootstrap resamples days with predictions fixed.

<details>
<summary>Reproduce MAP, MBR, oracle, CN ceiling, high-surprisal, era and paired results</summary>

```bash
python3 - --val-only <<'PY'
import json, math, sys
from pathlib import Path
import numpy as np

assert sys.argv[1:] == ["--val-only"]
d = json.loads(Path("results/paper1/wave4_accuracy_ablations.json").read_text())
assert d["val_only"] and d["cohort"]["split"] == "val"
rows, beams = d["ledger"]["trials"], d["nbest"]["trials"]
assert len(rows) == len(beams) == 713 and sum(r["words"] for r in rows) == 4675
days = np.array([r["day"] for r in rows])
folds = np.arange(len(rows)) % 2
weights = [0, .25, .5, .75, 1]

def rank(i, pools, w, *, native_unpadded=False):
    r, n = rows[i], beams[i]
    assert r["id"] == i and not n["w8"].get("pool_changes")
    f, groups = n["forced"], {}
    lm = dict(zip(n["lm_text"], n["w8"]["period"], strict=True))
    p_set = set(n["beam"]["P8"]) | set(n["beam"]["P16"])
    f_set = set(n["beam"]["F8"]) | set(n["beam"]["C32"])
    for p in dict.fromkeys(p for pool in pools for p in n["beam"][pool]):
        j = n["text"][p]
        if r["text"][j]:
            rev = f["P"][p] if (native_unpadded and p in p_set and p not in f_set) else f["F"][p]
            a = (1 - w) * f["C"][p] + w * rev
            groups.setdefault(j, []).append((a, f["bg"][p]))
    def score(j):
        peak, bg = max(groups[j], key=lambda pair: pair[0])
        a = peak + math.log(sum(math.exp(x - peak) for x, _ in groups[j]))
        return a - .22 * bg + .60 * lm[j] - len(r["text"][j].split())
    return [(j, score(j)) for j in sorted(groups, key=score, reverse=True)]

def errors(order):
    return np.array([r["edits"][ls[0][0]] for r, ls in zip(rows, order, strict=True)])

def crossfit(orders, labels):
    err = np.array([errors(o) for o in orders])
    choice = {k: int(err[:, labels != k].sum(axis=1).argmin()) for k in set(labels)}
    return [orders[choice[k]][i] for i, k in enumerate(labels)]

def distance(a, b):
    row = list(range(len(b) + 1))
    for x in a:
        prev, row = row, [row[0] + 1]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
    return row[-1]

def mbr_order(r, ls):
    tokens = [r["text"][j].split() for j, _ in ls]
    mass = [math.exp(s - ls[0][1]) for _, s in ls]
    risk = [sum(p * distance(a, b) for p, b in zip(mass, tokens)) for a in tokens]
    best = min(range(len(ls)), key=lambda idx: (risk[idx], -ls[idx][1], idx))
    return [ls[best]]

def report(pools, *, native_unpadded=False):
    orders = [[rank(i, pools.split(), w, native_unpadded=native_unpadded) for i in range(len(rows))] for w in weights]
    parity = crossfit(orders, folds)
    by_day = crossfit(orders, days)
    candidates = [[r["edits"][j] for j, _ in ls] for r, ls in zip(rows, parity)]
    oracle = [sum(min(e[:k]) for e in candidates) for k in (1, 2, 3, 4, 8, 16, 1000)]
    mbr_ed = errors([mbr_order(r, ls) for r, ls in zip(rows, parity)]).sum()
    print(f"{pools} (native_P={native_unpadded}): parity ranks {oracle} | day MAP {errors(by_day).sum()} | MBR {mbr_ed}")
    print("  Trial-text pairs:", sum(map(len, parity)))
    return parity, by_day, orders

base, day_base, _ = report("C16 F8")
for name, order in [("cv", base), ("day", day_base)]:
    assert [ls[0][0] for ls in order] == d["ledger"]["outputs"]["w8.UF8." + name]["text_index"]
wide, day_wide, grid = report("C32 F8")
assert wide == day_wide == grid[1]
report("C3 C8 C16 C32 F8 P8 P16", native_unpadded=False)
report("C3 C8 C16 C32 F8 P8 P16", native_unpadded=True)
print("Transferred weights:", errors([grid[1 if f else 2][i] for i, f in enumerate(folds)]).sum())
delta = errors(wide) - errors(base)
print("MAP vs UF8 saved, added:", -delta[delta < 0].sum(), delta[delta > 0].sum(),
      "| improved, worsened:", (delta < 0).sum(), (delta > 0).sum())

risk = [mbr_order(r, ls) for r, ls in zip(rows, wide)]
mbr_err = errors(risk)
or_err = np.array([min(r["edits"][j] for j, _ in ls) for r, ls in zip(rows, wide)])
miss = []
cn_trials = cn_edits = 0
for r, ls, oe in zip(rows, wide, or_err):
    pool_words = {word for j, _ in ls for word in r["text"][j].split()}
    m = sum(word not in pool_words for word in r["text"][0].split())
    miss.append(m)
    if oe > 0 and m == 0:
        cn_trials += 1; cn_edits += int(oe)
print("Missing tokens, trials:", sum(miss), sum(x > 0 for x in miss), "| CN scatter ceiling:", cn_trials, "trials,", cn_edits, "edits")
print("MBR edits:", mbr_err.sum(), "| improved, worsened vs MAP:", ((mbr_err - errors(wide)) < 0).sum(), ((mbr_err - errors(wide)) > 0).sum())
for label, mask in [("days 0-33", days <= 33), ("days 34-38", (days >= 34) & (days <= 38)),
                    ("days 39-44", days >= 39), ("bins > 1500", np.array([r["bins"] > 1500 for r in rows]))]:
    w = sum(rows[i]["words"] for i in np.where(mask)[0])
    print(f"  {label:11s}: n={mask.sum():3d}, words={w:4d}, MBR={mbr_err[mask].sum():3d} ({100*mbr_err[mask].sum()/w:.2f}%), oracle={or_err[mask].sum():3d}")

words = np.array([r["words"] for r in rows])
totals = np.array([[v[days == day].sum() for v in (delta, words)] for day in np.unique(days)])
draws = np.random.default_rng(42713).integers(len(totals), size=(20000, len(totals)))
diff, count = totals[draws].sum(axis=1).T
print("MAP vs UF8, pp:", np.percentile(100 * diff / count, [2.5, 97.5]))
PY
```

</details>

[ledger]: ../results/paper1/wave4_accuracy_ablations.json
[wave]: ../results/paper1/wave4_accuracy_ablations.md
[baseline]: ../results/paper1/t15_all45_small_frontier_s42/summary.json
[model]: ../src/bit_experiments/fettuccine_whisper.py
[archive]: ./PAPER1_COMPARISON_TABLE.md
[teacher]: ../scripts/train_fettuccine_whisper.py
[causal]: ../src/bit_experiments/causal_fettuccine_whisper.py
[q4]: ../results/paper1/qwen35_4b_eval.md
[ood]: ../scripts/eval_ood_rerank_ilme_mbr.py
[mwer]: ../scripts/train_sirloin_mwer.py
[coral]: ../results/paper1/sirloin_v3_stat_single_gelu_coral_s2conv_14ep_small_s42/final_ema_ood_breakdown/summary.json
[endpoint]: ../results/paper1/sirloin_v3_stationary_s2conv_t15aug_14ep_small_soup3/final_ema_ood_breakdown/summary.json
[rust]: ../mobile/android_bci/crates/bci-core/src/turn_rescorer.rs
[cli]: ../mobile/android_bci/crates/bci-cli/src/args.rs
[union]: ../mobile/android_bci/crates/bci-core/src/turn_rescorer/union.rs
[metrics]: ../src/bit_experiments/textmetrics.py
[ens]: ../src/bit_experiments/logit_ensemble.py
[ctc_train]: ../scripts/train_stage1_ctc.py
[rescore]: ../src/bit_experiments/rescoring.py
[ctc_dec]: ../src/bit_experiments/ctc_lm_decoder.py
[scaler]: ../src/bit_experiments/causal_online_scaler.py
[unsup]: ../src/bit_experiments/unsupervised_lie_recal.py
