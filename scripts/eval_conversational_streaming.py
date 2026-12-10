"""Replay historical validation recordings as uncued, continuous neural streams."""
import argparse
from collections import Counter, defaultdict
from copy import copy
from contextlib import ExitStack
from itertools import zip_longest
import json
import math
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
from transformers import GenerationMixin
from transformers.modeling_outputs import BaseModelOutput

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import build_historical_t15_alignments as align
import eval_causal_streaming as streaming
from bit_experiments import causal_fettuccine_whisper as cw, fettuccine_data as fd
from bit_experiments.conversational_streaming import (
    ConversationalRollingController, Observation, confidence_metrics, endpoint_metrics,
    false_wakes_per_minute, false_words_per_minute, score_stream, silence_donor_ranges, validate_quiet_tail,
)
from bit_experiments import kunz_listening as kunz
from bit_experiments.causal_online_scaler import AllFrameEMAScaler, TurnGatedFixedMixScaler, detector_states
from bit_experiments.continuous_sequence_stats import multi_seed_summary, RATIOS
from bit_experiments.fettuccine_streaming import token_word_boundaries
from bit_experiments.textmetrics import aligned_indices, normalize

SUITES = ("uncued_single", "chains", "pause_sweep", "pure_silence", "midpause", "confidence")


SEQUENCE_SUITES = {"full_seq", "listening_splice_4arm"}
EXTENDED_SUITES = SEQUENCE_SUITES | {"passive_listening"}
SPLICE_ARMS = ("A_same_session_silence", "B_kunz_rest", "C_kunz_listening", "D_kunz_attempted")

WAKE_MODES = ("ctc_gated_decoder", "ctc_or_nsp", "decoder_only")


def word_confidences(tokenizer, ids, logprobs):
    for a, b, word in token_word_boundaries(tokenizer, ids):
        lexical = [logprobs[i] for i in range(a, b)
                   if normalize(tokenizer.decode([ids[i]], skip_special_tokens=True)).strip(" -'")]
        yield word, math.exp(sum(lexical) / len(lexical)) if lexical else 0.


class TurnReviser:
    @staticmethod
    def validate_manifest(reviser_manifest, manifest, reviser_info, info):
        if (reviser_manifest.get("future") == [] or manifest.get("future") == []) and reviser_manifest != manifest:
            raise ValueError("Reviser historical manifest mismatch for all-days replay")
        for key in ("past", "train_index_sha256", "val_index_sha256"):
            if not reviser_manifest.get(key) or reviser_manifest[key] != manifest.get(key):
                raise ValueError(f"Reviser historical manifest mismatch: {key}")
        if (reviser_info["dataset"] != info["dataset"]
                or int(reviser_info["in_channels"]) != int(info["in_channels"])):
            raise ValueError("Reviser dataset or channel count mismatch")

    def __init__(self, args, manifest, info):
        directory = args.reviser_ckpt_dir
        checkpoint, self.sha256 = fd.load_checkpoint(directory / args.reviser_checkpoint_file)
        reviser_info = fd.read_run_info(directory)
        self.validate_manifest(checkpoint.get("manifest") or {}, manifest, reviser_info, info)
        self.model, self.tokenizer = fd.load_model(directory)
        fd.restore(self.model, checkpoint["model"])
        self.model.configure("zero_shot", adapt_augment="off")
        # The explicit decoder prompt already includes the Whisper control tokens (Transformers 4).
        self.model.whisper.generation_config.forced_decoder_ids = None
        self.device = torch.device(args.device)
        self.day_id = -1
        self.model.to(device=self.device, dtype=torch.float32).eval().requires_grad_(False)
        self.prompt = list(self.tokenizer.prefix_tokens)
        self.max_tokens = args.max_tokens
        self.beam_size = args.reviser_beam_size
        self.length_penalty = args.reviser_beam_len_pen

    def _beam(self, clip):
        whisper = self.model.whisper
        cfg, gen = whisper.config, whisper.generation_config
        encoded = self.model.encode([clip], **fd.day_options(self.model, [self.day_id]))
        out = GenerationMixin.generate(
            whisper, encoder_outputs=encoded,
            attention_mask=torch.ones(encoded.last_hidden_state.shape[:2], dtype=torch.long, device=self.device),
            decoder_input_ids=torch.tensor([self.prompt], device=self.device),
            num_beams=self.beam_size, length_penalty=self.length_penalty, do_sample=False,
            max_new_tokens=min(self.max_tokens, cfg.max_target_positions - len(self.prompt) + 1),
            max_length=None, decoder_start_token_id=self.prompt[0],
            eos_token_id=cfg.eos_token_id, pad_token_id=cfg.pad_token_id,
            suppress_tokens=sorted(set(gen.suppress_tokens or ()) | set(range(cfg.eos_token_id + 1, cfg.vocab_size))),
            begin_suppress_tokens=gen.begin_suppress_tokens or None,
            return_dict_in_generate=True, output_scores=True,
        )
        tokens = out.sequences[0, len(self.prompt):].tolist()
        if cfg.eos_token_id in tokens:
            tokens = tokens[:tokens.index(cfg.eos_token_id)]
        # Follow the winning beam ancestry through the per-step token log probabilities.
        scores = whisper.compute_transition_scores(out.sequences, out.scores, out.beam_indices,
                                                   normalize_logits=False)
        return tokens, scores[0, :len(tokens)].tolist()

    @torch.inference_mode()
    def revise(self, clip, *, live_words):
        with fd.autocast(self.device):
            clip = clip.to(device=self.device, dtype=torch.float32)
            if self.beam_size == 1:
                options = fd.day_options(self.model, [self.day_id])
                tokens = self.model.greedy([clip], self.prompt, self.max_tokens, **options)[0].tokens
                if not tokens:
                    return []
                # Offline greedy retains only the mean. Score the selected tokens under teacher forcing.
                inputs = torch.tensor([self.prompt + tokens[:-1]], device=self.device)
                logits = self.model([clip], inputs, **options)[0, len(self.prompt)-1:].float()
                scores = logits.log_softmax(-1).gather(1, inputs.new_tensor(tokens)[:, None])[:, 0].tolist()
            else:
                tokens, scores = self._beam(clip)
        return list(word_confidences(self.tokenizer, tokens, scores))


class Decoder:
    def __init__(self, model, tokenizer, args, *, use_incremental: bool = True):
        self.model, self.tokenizer, self.args = model, tokenizer, args
        self.use_incremental = bool(use_incremental)
        self.eos = model.whisper.config.eos_token_id
        self.prompt = list(tokenizer.prefix_tokens)
        self.day_id = -1
        self.reset()

    def _reset_incremental(self):
        self._inc_state = None
        self._inc_raw = None
        self._inc_hidden_buf = None
        self._inc_ctc_buf = None

    def reset(self):
        self._activity_input = self._activity_encoding = None
        self._reset_incremental()
        self.policy = streaming.make_policies([self.args.policy])[self.args.policy]
        self.ids, self.lps = (), ()

    def _can_incremental_for(self, raw: torch.Tensor) -> bool:
        if not getattr(self, "use_incremental", True):
            return False
        m = self.model
        if getattr(m, "training", False) or getattr(m, "unet_causal_mode", None) not in cw.FRAME_CAUSAL_MODES:
            return False
        if getattr(m, "lookahead_bins", None) != 0 or not bool(getattr(m, "causal_unet", False)):
            return False
        if not (hasattr(m, "init_incremental_state") and hasattr(m, "encode_chunk_incremental")):
            return False
        if m.chunk_bins % m.adapter.quantum != 0 or raw.ndim != 2 or raw.shape[1] != m.in_channels or not len(raw):
            return False
        cap = m.neural_capacity or m.max_source_positions
        eff_len = min(len(raw), m.neural_capacity) if m.neural_capacity is not None else len(raw)
        return 0 < eff_len <= cap

    def _encode_incremental(self, raw: torch.Tensor) -> BaseModelOutput:
        m = self.model
        trial = raw[: m.neural_capacity] if m.neural_capacity is not None else raw
        n_total = int(trial.shape[0])
        day_val = int(self.day_id) if getattr(m, "day_input", None) is not None else None
        sink = int(m.prefix_sink_bins)
        cap = int(m.neural_capacity or m.max_source_positions)
        chunk_bins = int(m.chunk_bins)

        can_continue = (
            self._inc_state is not None
            and self._inc_raw is not None
            and self._inc_state.pending_chunk is None
            and self._inc_state.day_id == day_val
            and self._inc_raw.device == trial.device
            and self._inc_raw.dtype == trial.dtype
            and 0 < len(self._inc_raw) <= n_total
            and len(self._inc_raw) == self._inc_state.pos_offset
            and len(self._inc_raw) % chunk_bins == 0
            and torch.equal(trial[: len(self._inc_raw)], self._inc_raw)
        )
        if not can_continue:
            state = m.init_incremental_state(
                batch_size=1, max_neural_bins=cap, device=trial.device, dtype=None, day_id=day_val
            )
            d_model = int(m.whisper.config.d_model)
            w_dtype = m.adapter.project.weight.dtype
            hidden_buf = torch.empty((1, sink + cap, d_model), device=trial.device, dtype=w_dtype)
            if sink:
                hidden_buf[:, :sink] = state.sink_hidden.to(dtype=w_dtype)
            ctc_dim = int(m.ctc_head[-1].out_features)
            ctc_buf = torch.empty((1, cap, ctc_dim), device=trial.device, dtype=w_dtype)
            self._inc_state = state
            self._inc_hidden_buf = hidden_buf
            self._inc_ctc_buf = ctc_buf
            prev_len = 0
        else:
            state = self._inc_state
            hidden_buf = self._inc_hidden_buf
            ctc_buf = self._inc_ctc_buf
            prev_len = len(self._inc_raw)

        if n_total > prev_len:
            pos = prev_len
            for blk in trial[prev_len:n_total].split(chunk_bins):
                b_len = int(blk.shape[0])
                h, ctc_l, state = m.encode_chunk_incremental(
                    blk.unsqueeze(0), state, final=(b_len < chunk_bins)
                )
                hidden_buf[:, sink + pos : sink + pos + b_len] = h.to(dtype=hidden_buf.dtype)
                ctc_buf[:, pos : pos + b_len] = ctc_l.to(dtype=ctc_buf.dtype)
                pos += b_len
            if n_total % chunk_bins == 0 and state.pending_chunk is None:
                self._inc_raw = trial.clone()
            else:
                self._reset_incremental()

        total_enc = sink + n_total
        lengths = torch.tensor([total_enc], dtype=torch.long, device=trial.device)
        out = BaseModelOutput(last_hidden_state=hidden_buf[:, :total_enc])
        out.__dict__.update(
            valid_lengths=lengths,
            valid_lengths_cpu=[total_enc],
            encoder_attention_mask=m._build_cross_attn_mask(lengths, total_enc),
            window_offsets=torch.zeros_like(lengths),
            ctc_logits=ctc_buf[:, :n_total],
        )
        return out

    def encode(self, raw):
        if self._can_incremental_for(raw):
            return self._encode_incremental(raw)
        self._reset_incremental()
        return self.model.encode([raw], apply_jitter=False, **fd.day_options(self.model, [self.day_id]))

    def activity(self, raw):
        self._activity_input, self._activity_encoding = raw, self.encode(raw)
        ctc_logits = getattr(self._activity_encoding, "ctc_logits", None)
        if ctc_logits is not None:
            tail_lp = ctc_logits[:, -32:].float().log_softmax(-1)
            return (1 - tail_lp[0, :, cw.CTC_BLANK_ID].exp()).tolist()
        probs, lengths = self.model.ctc_log_probs(self._activity_encoding)
        return (1 - probs[0, :int(lengths[0]), cw.CTC_BLANK_ID].exp())[-32:].tolist()

    def activity_kth_batch(self, windows, days, k: int) -> list[float]:
        """Compute k-th highest non-blank CTC probability across the trailing 32 frames for a batch of windows."""
        if not windows:
            return []
        opts = fd.day_options(self.model, [int(d) for d in days])
        enc = self.model.encode(windows, apply_jitter=False, **opts)
        probs, lengths = self.model.ctc_log_probs(enc)
        valid_cpu = getattr(enc, "valid_lengths_cpu", None)
        if valid_cpu is not None:
            sink = int(getattr(self.model, "prefix_sink_bins", 0))
            lens = [int(n) - sink for n in valid_cpu]
        else:
            lens = [int(n) for n in lengths.tolist()]
        first_len = lens[0]
        if all(n == first_len for n in lens):
            tail_w = min(32, first_len)
            if tail_w < k:
                return [-1.0] * len(windows)
            act = 1.0 - probs[:, first_len - tail_w : first_len, cw.CTC_BLANK_ID].exp()
            return act.topk(k, dim=-1).values[:, k - 1].tolist()
        out: list[float] = []
        for r, n in enumerate(lens):
            tail_w = min(32, n)
            if tail_w < k:
                out.append(-1.0)
            else:
                act_r = 1.0 - probs[r, n - tail_w : n, cw.CTC_BLANK_ID].exp()
                out.append(float(act_r.topk(k, dim=-1).values[k - 1].item()))
        return out

    def decode(self, raw, time_bin, *, final=False):
        enc = self._activity_encoding if self._activity_input is raw else self.encode(raw)
        self._activity_input = self._activity_encoding = None
        st = self.policy
        committed = [st.committed_ids]
        kw = dict(allow_wait=not final and self.model.stop_mode == "nocaptions", allow_empty_start=True)
        if self.args.beam_size > 1:
            out = self.model.streaming_beam(enc, self.prompt, committed, self.args.max_tokens,
                                            max_total_tokens=self.args.max_tokens, beam_size=self.args.beam_size,
                                            length_penalty=getattr(self.args, "beam_len_pen", .6), **kw)
        else:
            out = self.model.streaming_greedy(enc, self.prompt, committed, self.args.max_tokens, **kw)
        ids = tuple(out.tokens[0])
        # Decoder returns placeholders for forced tokens. Preserve their observed scores.
        k = len(st.committed_ids)
        lps = self.lps[:k] + tuple(out.logprobs[0][k:])
        extra = {}
        if isinstance(st, streaming.TailHystPolicyState) and st.needs_hysteresis_check(self.tokenizer, ids, final):
            tails = st.hysteresis_tails(ids)
            stop = self.model.wait_token_id if kw["allow_wait"] else self.eos
            prev, cand = self.model.score_tails_from_encoder(enc, [0, 0], self.prompt, committed * 2,
                                                              list(tails), [stop, stop])
            extra.update(score_prev=prev, score_cand=cand)
        st.step(self.tokenizer, ids, lps, time_bin * 20, final, ended=out.ended[0],
                no_speech_prob=out.no_speech_probs[0], **extra)
        chosen = tuple(st.display_ids) if isinstance(st, streaming.TailHystPolicyState) else ids
        if chosen == ids:
            self.ids, self.lps = ids, lps
        scored = list(word_confidences(self.tokenizer, chosen, self.lps))
        words = tuple(w for w, _ in scored)
        conf = tuple(c for _, c in scored)
        stop = out.stop_tokens[0] if chosen == ids and (out.ended[0] or out.waited[0]) else None
        return Observation(words, conf, len(st.committed_words), stop, out.no_speech_probs[0])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val-only", action="store_true", required=True)
    p.add_argument("--all-days", action="store_true", help="Require an all-days checkpoint for validation replay")
    for name in ("cache", "checkpoint-dir", "alignments", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--checkpoint-file", default="BEST.pt")
    p.add_argument("--reviser-ckpt-dir", type=Path)
    p.add_argument("--reviser-checkpoint-file", default="BEST.pt")
    p.add_argument("--reviser-beam-size", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--reviser-beam-len-pen", type=float, default=.6)
    p.add_argument("--w-reviser-preroll", type=int, help="Defaults to the live preroll")
    p.add_argument("--no-reviser-trim-hold", action="store_false", dest="reviser_trim_hold")
    p.add_argument("--w-reviser-max", type=int, default=1500)
    p.add_argument("--reviser-min-lead-bins", type=int, help="Defaults to 112 for T15 and 16 for T12")
    p.add_argument("--reviser-max-len-delta", type=int, default=2)
    p.add_argument("--frozen-aligner-ckpt", type=Path, help="Historical scratch aligner for future validation days")
    p.add_argument("--days", help="Comma-separated validation day indices (default: historical)")
    p.add_argument("--suites", default=",".join(SUITES))
    for behavior in kunz.BLOCKS:
        p.add_argument(f"--{behavior}-mat", type=Path)
    p.add_argument("--seeds", default="42,43,44", help="Within-session ordering seeds")
    p.add_argument("--full-seq-gap-sec", type=float, default=5.12)
    p.add_argument("--listening-turn-sec", type=float, default=5.12)
    p.add_argument("--causal-scaler", choices=("none", "turn_gated_fixed_mix", "all_frame_ema"), default="none")
    p.add_argument("--raw-val-h5", type=Path, help="Validation-only raw export with val_index_sha256 and "
                   "dataset attributes, val/{trial_id} raw matrices and prior/{day}/{mean,variance} from earlier data")
    p.add_argument("--chain-turns", default="2,3,5")
    p.add_argument("--inter-turn-pauses-sec", default="0.5,2,5,15,60")
    p.add_argument("--pure-silence-sec", type=float, default=60.)
    p.add_argument("--midpause-sec", default="0,1.5,3,5")
    p.add_argument("--tail-sec", type=float, default=4., help="Recorded session silence appended for endpoint observation")
    p.add_argument("--wake-modes", "--wake-mode", default=",".join(WAKE_MODES))
    p.add_argument("--calibrate-ctc-on-train", action="store_true")
    p.add_argument("--policy", choices=("la3", *streaming.PILOT_POLICY_NAMES), default="la3")
    p.add_argument("--beam-size", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--all-turn-wake-modes", action="store_true",
                   help="Replay chains and midpause under every requested wake mode")
    for cap in ("max-chains", "max-midpause-trials", "max-silence-sessions"):
        p.add_argument("--" + cap, type=int, default=0)
    p.add_argument("--max-trials", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--w-preroll", type=int, default=144)
    p.add_argument("--ctc-thresh", type=float, default=.35)
    p.add_argument("--ctc-min-frames", type=int, default=2)
    p.add_argument("--nsp-wake-thresh", type=float, default=.5)
    p.add_argument("--eos-hold-quanta", type=int, default=5)
    p.add_argument("--quiet-tail-quanta", type=int, default=0,
                   help="Finalize after this many CTC-quiet 320 ms quanta with unchanged words and WAIT/EOS. "
                        "Use zero to disable or a value at least as large as --eos-hold-quanta.")
    p.add_argument("--false-wake-abort-quanta", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def replay(raw, decoder, args, mode, arm, observe=None, *, trace=None, scaler=None, partner_spans=(), allow_scaler_update=False, normalized_out=None):
    decoder.reset()
    if arm == "rolling_controller":
        revision = {}
        if getattr(decoder, "reviser", None) is not None:
            revision = dict(reviser=decoder.reviser, w_reviser_preroll=args.w_reviser_preroll,
                            reviser_trim_hold=args.reviser_trim_hold, w_reviser_max=args.w_reviser_max,
                            reviser_min_lead_bins=args.reviser_min_lead_bins or 0,
                            reviser_max_len_delta=args.reviser_max_len_delta)
        active = getattr(args, "w_active", 1488)
        c = ConversationalRollingController(decoder, wake_mode=mode, w_active=active,
                w_preroll=min(args.w_preroll, active - 16),
                eos_id=decoder.eos, ctc_thresh=args.ctc_thresh, ctc_min_frames=args.ctc_min_frames,
                nsp_wake_thresh=args.nsp_wake_thresh, eos_hold_quanta=args.eos_hold_quanta,
                quiet_tail_quanta=args.quiet_tail_quanta,
                false_wake_abort_quanta=args.false_wake_abort_quanta, **revision)
        active_quanta = []
        scaler_floor = 0
        gated = isinstance(scaler, TurnGatedFixedMixScaler)
        partner_mask = None
        if gated and len(partner_spans):
            partner_mask = np.zeros(len(raw), dtype=bool)
            for lo, hi in partner_spans:
                partner_mask[lo:hi] = True
        for end in range(16, len(raw) + 1, 16):
            chunk = raw[end-16:end]
            if scaler is not None:
                chunk = torch.from_numpy(scaler.transform(chunk.cpu().numpy()))
            if normalized_out is not None:
                normalized_out[end-16:end] = chunk.cpu().numpy()
            chunk = chunk.to(args.device)
            prior_turns = len(c.turns)
            was_speaking = c.state == "SPEAKING"
            c.step(chunk, track_activity=trace is not None or gated)
            if gated:
                active_quanta.append(bool(c.gate_fired and (was_speaking or c.state == "SPEAKING")))
            if gated and len(c.turns) > prior_turns:
                turn = c.turns[-1]
                wake = turn["wake_bin"]
                start = max(scaler_floor, wake - args.w_preroll)
                eligible = allow_scaler_update(wake, end) if callable(allow_scaler_update) else allow_scaler_update
                reason = turn.get("endpoint_reason", "eos_hold" if turn["from_eos_hold"] else "timeout")
                if eligible and turn["live_words"] and reason in ("eos_hold", "quiet_tail"):
                    hold = c.hold if reason == "eos_hold" else c.quiet_tail_quanta
                    stop = end - (hold - 1) * c.quantum_bins
                    frames = raw[start:stop].cpu().numpy()
                    activity = np.repeat(active_quanta[start//16:stop//16], 16)
                    if partner_mask is not None:
                        keep = ~partner_mask[start:stop]
                        frames, activity = frames[keep], activity[keep]
                    if len(frames):
                        scaler.finalize_turn(frames, detector_states(activity, len(scaler.weights)))
                scaler_floor = end
            if trace is not None:
                trace["speaking"].append(c.state == "SPEAKING")
                trace["gate"].append(c.gate_score)
                trace.setdefault("gate_fired", []).append(bool(c.gate_fired))
            if observe is not None:
                observe(end, c)
        turns = c.turns
        if c.reviser is None and trace is None:
            keys = ("end_bin", "words", "endpoint_reason") if c.quiet_tail_quanta else ("end_bin", "words")
            turns = [{k: t[k] for k in keys} for t in turns]
        return turns, c.pending, c.events, c.display_bins, c.idle_ends
    # Matched 1488-bin sliding context. The naive policy keeps its prompt across turns.
    obs = None
    ends = list(range(16, len(raw) + 1, 16))
    if arm == "cued" and len(raw) % 16:
        ends.append(len(raw))
    for end in ends:
        final = arm == "cued" and end == len(raw)
        window = raw[max(0, end-1488):end].to(args.device)
        if final:
            pad = min(getattr(args, "flush_bins", 24), 1488 - len(window))
            window = torch.cat((window, window.new_zeros((pad, window.shape[1]))))
        obs = decoder.decode(window, end, final=final)
    pending = list(zip(obs.words, obs.confidence, [ends[-1]] * len(obs.words))) if obs else []
    if arm == "cued":
        return [dict(end_bin=len(raw), words=pending)], [], [("cued_end", len(raw))], [], []
    return [], pending, [], [], []


def assigned_releases(turns, boundaries, n_references):
    """The first release in each reference window owns it. Additional releases are insertions."""
    assigned = set()
    for turn in turns:
        owner = int(np.searchsorted(boundaries, turn["end_bin"], side="left"))
        extra = owner >= n_references or owner in assigned
        assigned.add(owner)
        yield turn, owner, extra


def delivered_scores(references, turns, boundaries):
    assigned = {}
    extra_words = defaultdict(int)
    extra = 0
    for turn, owner, is_extra in assigned_releases(turns, boundaries, len(references)):
        if is_extra:
            extra += 1
            extra_words[owner] += len(turn["words"])
        else:
            assigned[owner] = turn["words"]
    missed = sum(len(ref) for k, ref in enumerate(references) if k not in assigned)
    scores = []
    for k, ref in enumerate(references):
        hyp = [r[0] for r in assigned.get(k, [])]
        edits, _ = aligned_word_accuracy(ref, hyp)
        scores.append(dict(words=len(ref), edits=edits + extra_words[k]))
    edits = sum(s["edits"] for s in scores) + extra_words[len(references)]
    words = sum(map(len, references))
    return dict(turn_scores=scores, expected_turns=len(references), delivered_turns=len(turns), missed_turns=len(references)-len(assigned),
                extra_turns=extra, missed_turn_deletions=missed, delivered_turn_edits=edits, reference_words=words,
                delivered_turn_wer=edits/words if words else None)


def aligned_word_accuracy(reference, hypothesis):
    alignment = aligned_indices(reference, hypothesis)
    hits = {i for i, j in alignment if i is not None and j is not None and reference[i] == hypothesis[j]}
    return len(alignment) - len(hits), hits


def revision_counts(references, turns, boundaries):
    """Compare each release against the same reference used for delivered-turn WER."""
    counts = Counter()
    reasons = Counter()
    for turn, owner, is_extra in assigned_releases(turns, boundaries, len(references)):
        live = [w for w, _, _ in turn["live_words"]]
        final = [w for w, _, _ in turn["words"]]
        ref = [] if is_extra else references[owner]
        counts["pass2_calls"] += turn["reviser_called"]
        counts["pass2_turns_revised"] += turn["revised"]
        counts["pass2_live_words"] += len(live)
        reason = turn["reviser_fallback_reason"]
        if reason is not None:
            reasons[reason] += 1
        if live == final:
            continue
        counts["pass2_word_edits"] += sum(i is None or j is None or live[i] != final[j]
                                          for i, j in aligned_indices(live, final))
        old_edits, old_hits = aligned_word_accuracy(ref, live)
        new_edits, new_hits = aligned_word_accuracy(ref, final)
        delta = old_edits - new_edits
        counts["pass2_turns_helped"] += delta > 0
        counts["pass2_turns_hurt"] += delta < 0
        counts["pass2_edits_helped"] += max(delta, 0)
        counts["pass2_edits_hurt"] += max(-delta, 0)
        counts["pass2_correct_broken"] += len(old_hits - new_hits)
        counts["pass2_wrong_fixed"] += len(new_hits - old_hits)
    return {k: counts[k] for k in REVISION_COUNTS} | dict(pass2_fallback_counts=dict(reasons))


REVISION_COUNTS = (
    "pass2_calls", "pass2_turns_revised", "pass2_live_words", "pass2_word_edits",
    "pass2_turns_helped", "pass2_turns_hurt", "pass2_edits_helped", "pass2_edits_hurt",
    "pass2_correct_broken", "pass2_wrong_fixed",
)


def revision_rates(counts):
    def ratio(n, d):
        return counts[n] / counts[d] if counts[d] else None
    rates = dict(live_stream_wer=ratio("live_stream_edits", "reference_words"),
                 live_delivered_turn_wer=ratio("live_delivered_turn_edits", "reference_words"),
                 pass2_turns_revised_frac=ratio("pass2_turns_revised", "delivered_turns"),
                 pass2_word_revision_rate=ratio("pass2_word_edits", "pass2_live_words"))
    for key in ("live_wake_in_gap_committed", "revised_gap_committed"):
        if key in counts:
            rates[f"{key}_fwpm"] = false_words_per_minute(counts[key], counts["silence_bins"] / 50)
    if "revised_gap_committed_fwpm" in rates:
        rates["revised_gap_fwpm"] = rates["revised_gap_committed_fwpm"]
    return rates


def decoder_for_day(decoder, day):
    """Bind both passes to one cache day. Independent recordings keep the identity map."""
    if not hasattr(decoder, "day_id"):
        return decoder
    session = copy(decoder)
    session.day_id = int(day)
    session.reset()
    if hasattr(getattr(decoder, "reviser", None), "day_id"):
        session.reviser = copy(decoder.reviser)
        session.reviser.day_id = session.day_id
    return session


def evaluate_day(split, day_ids, selected, intervals, decoder, args, suites, rng, counts=None, quotas=None,
                 *, synthetic_if_no_donors=False, include_cued=True):
    if counts is None:
        counts = defaultdict(int)

    def take(suite, limit):
        if quotas is not None and counts[suite] >= quotas.get(suite, float("inf")):
            return False
        if limit and counts[suite] >= limit:
            return False
        counts[suite] += 1
        return True

    decoder = decoder_for_day(decoder, split.days[day_ids[0]])
    raw = {i: split.spikes(i).to(args.device) for i in day_ids}
    refs = {i: normalize(split.reference(i)).split() for i in day_ids}
    modes = args.wake_modes.split(",")
    turn_modes = modes if args.all_turn_wake_modes else modes[:1]
    revising = getattr(args, "reviser_ckpt_dir", None) is not None
    ranges = silence_donor_ranges(
        ((i, split.days[i], len(raw[i])) for i in day_ids), intervals).get(split.days[day_ids[0]], [])
    donors = [i for i, _, _ in ranges]
    pool = [raw[i][start:end] for i, start, end in ranges]

    synthetic = synthetic_if_no_donors and not pool

    def silence(seconds):
        remaining = round(seconds * 50)
        if synthetic:
            return raw[day_ids[0]].new_zeros((remaining, split.in_channels))
        pieces = []
        while pool and remaining:
            for index in rng.permutation(len(pool)):
                lead = pool[index]
                size = min(remaining, len(lead))
                start = int(rng.integers(len(lead) - size + 1))
                pieces.append(lead[start:start + size])
                remaining -= size
                if not remaining:
                    break
        return torch.cat(pieces) if pieces else raw[day_ids[0]][:0]

    def measure(suite, ids, signal, *, arm="rolling_controller", mode=None, condition="",
                gap=(0, 0), guard=0, speech_end=None, interior=None, resume_bin=None, boundaries=()):
        mode = mode or modes[0]
        two_pass = revising and arm == "rolling_controller"
        seen_live, seen_revised = set(), set()

        def observe(end, controller):
            if end > resume_bin:
                return
            ref = refs[ids[0]]
            def remember(key, seen):
                display = [r[0] for t in controller.turns for r in t.get(key, t["words"])]
                display.extend(r[0] for r in controller.pending)
                seen.update(i for i, j in aligned_indices(ref, display)
                            if i is not None and j is not None and ref[i] == display[j])
            remember("live_words", seen_live)
            if two_pass:
                remember("words", seen_revised)

        callbacks = (observe,) if interior is not None else ()
        turns, pending, events, displays, idle_ends = replay(signal, decoder, args, mode, arm, *callbacks)
        references = [refs[i] for i in ids]
        records = [r for t in turns for r in t["words"]] + pending
        scores, samples, _, _ = score_stream(references, records)
        delivery = delivered_scores(references, turns, boundaries)
        live_records = records
        paired = {}
        if two_pass:
            live_turns = [t | dict(words=t["live_words"]) for t in turns]
            live_records = [r for t in live_turns for r in t["words"]] + pending
            live_scores, samples, _, _ = score_stream(references, live_records)
            live_delivery = delivered_scores(references, live_turns, boundaries)
            paired = revision_counts(references, turns, boundaries)
            paired.update(live_stream_edits=sum(s["edits"] for s in live_scores),
                          live_delivered_turn_edits=live_delivery["delivered_turn_edits"])
        post_hits = 0
        if interior is not None:
            ref = refs[ids[0]]
            def recovered(records, seen, after_resume):
                hyp = [r[0] for r in records]
                return sum(i is not None and i >= interior and i not in seen and j is not None
                           and ref[i] == hyp[j] and after_resume[j] for i, j in aligned_indices(ref, hyp))
            post_hits = recovered(live_records, seen_live, [r[2] > resume_bin for r in live_records])
            if two_pass:
                # Revised text becomes available at release. Pending words retain their live arrival.
                available = [t["end_bin"] > resume_bin for t in turns for _ in t["words"]]
                revised_hits = recovered(records, seen_revised, available + [r[2] > resume_bin for r in pending])
                paired.update(revised_post_pause_hits=revised_hits,
                              live_post_pause_recovery_rate=post_hits / (len(ref) - interior),
                              revised_post_pause_recovery_rate=revised_hits / (len(ref) - interior))
        n_words = delivery["reference_words"]
        stream_edits = sum(s["edits"] for s in scores)
        ends = [b for kind, b in events if kind == "endpoint"]
        valid_ends = [b for b in ends if speech_end is not None and b >= speech_end]
        # A wake anywhere inside annotated silence is false, including wakes that later abort.
        gap_end = min(gap[1], len(signal) // 16 * 16)
        gap_start = min(gap_end, gap[0] + guard)
        silence_quanta = sum(gap[0] < b <= gap_end for b in range(16, gap_end + 1, 16))
        idle_quanta = sum(gap[0] < b <= gap_end for b in idle_ends)
        idle_bins = sum(max(0, min(b, gap_end) - max(b-16, gap[0])) for b in idle_ends)
        def in_gap(b):
            return gap_start < b <= gap_end
        def in_full_gap(quantum_end):
            # A controller event at this exclusive end has consumed through bin quantum_end - 1.
            return gap[0] <= quantum_end - 1 < gap_end
        if two_pass:
            if suite != "midpause":
                gap_turns = [t for t in turns if in_full_gap(t["wake_bin"])]
                pending_in_gap = sum(in_full_gap(arrival) for _, _, arrival in pending)
                paired["live_wake_in_gap_committed"] = pending_in_gap + sum(len(t["live_words"]) for t in gap_turns)
                paired["revised_gap_committed"] = pending_in_gap + sum(len(t["words"]) for t in gap_turns)
            paired.update(revision_rates(delivery | paired | dict(silence_bins=max(0, gap_end - gap[0]))))
        return dict(suite=suite, condition=condition, arm=arm, wake_mode=mode, **paired,
                    day=int(split.days[day_ids[0]]), trial_ids=ids, silence_source_trials=donors,
                    silence_source="synthetic_zero" if synthetic else ("recorded" if pool else "unavailable"),
                    references=references, turns=turns, pending=pending, events=events,
                    **delivery, stream_wer=stream_edits / n_words if n_words else None,
                    full_gap_committed=sum(in_full_gap(r[2]) for r in live_records),
                    full_gap_displayed=sum(gap[0] < b <= gap_end for b in displays),
                    stream_turn_scores=scores, samples=samples, confidence_at_release=[c for c, _ in samples], silence_bins=max(0, gap_end - gap[0]),
                    idle_bins=idle_bins, fwpm_bins=gap_end-gap_start, silence_quanta=silence_quanta, idle_quanta=idle_quanta,
                    committed_false_words=sum(in_gap(r[2]) for r in live_records),
                    displayed_false_words=sum(in_gap(b) for b in displays),
                    false_wakes=sum(kind == "wake" and gap[0] < b <= gap_end for kind, b in events),
                    premature=any(b < speech_end for b in ends) if speech_end is not None else None,
                    timeout=not valid_ends if speech_end is not None else not ends,
                    lag_ms=(valid_ends[0]-speech_end)*20 if valid_ends else None,
                    second_half_hits=post_hits,
                    second_half_words=len(refs[ids[0]])-interior if interior is not None else 0)

    tail = silence(args.tail_sec)
    for i in selected:
        iv = intervals.get(i)
        end = iv[-1][1] / 20 if iv else None
        if suites & {"uncued_single", "confidence"}:
            for mode in modes:
                row = measure("uncued_single", [i], torch.cat((raw[i], tail)), speech_end=end, mode=mode)
                for suite in ("uncued_single", "confidence"):
                    if suite in suites:
                        yield row | dict(suite=suite)
            if include_cued and "uncued_single" in suites:
                yield measure("uncued_single", [i], raw[i], arm="cued")
        if ("midpause" in suites and pool and iv and len(iv) == len(refs[i]) >= 6
                and take("midpause", args.max_midpause_trials)):
            middle = len(iv) // 2
            boundary = iv[middle-1][1] // 20
            for sec in map(float, args.midpause_sec.split(",")):
                pause = silence(sec)
                signal = torch.cat((raw[i][:boundary], pause, raw[i][boundary:], tail))
                for mode in turn_modes:
                    yield measure("midpause", [i], signal, mode=mode, condition=str(sec), interior=middle, resume_bin=boundary+len(pause),
                                  speech_end=end + len(pause))
    if "pure_silence" in suites and (pool or synthetic) and take("pure_silence", args.max_silence_sessions):
        signal = silence(args.pure_silence_sec)
        for mode in modes:
            yield measure("pure_silence", [], signal, gap=(0, len(signal)), mode=mode)
    ordered = np.random.default_rng([args.seed, int(split.days[day_ids[0]])]).permutation(selected).tolist()
    if "chains" in suites:
        for k in map(int, args.chain_turns.split(",")):
            for start in range(0, len(ordered)-k+1, k):
                if not take("chains", args.max_chains):
                    break
                ids = ordered[start:start+k]
                signal = torch.cat([raw[i] for i in ids] + [tail])
                # Allow the preceding turn to finalize during the next trial's annotated lead-in.
                starts = np.cumsum([len(raw[i]) for i in ids[:-1]])
                boundaries = [start + (intervals[i][0][0] // 20 if intervals.get(i) else 0)
                              for start, i in zip(starts, ids[1:], strict=True)]
                yield measure("chains", ids, signal, arm="naive_no_reset", condition=str(k), boundaries=boundaries)
                for mode in turn_modes:
                    yield measure("chains", ids, signal, mode=mode, condition=str(k), boundaries=boundaries)
    if "pause_sweep" in suites and pool:
        for a, b in zip(ordered[::2], ordered[1::2]):
            if not intervals.get(a) or not intervals.get(b):
                continue
            if not take("pause_sweep", args.max_chains):
                break
            end_a = math.ceil(intervals[a][-1][1] / 20)
            onset_b = intervals[b][0][0] // 20
            for sec in map(float, args.inter_turn_pauses_sec.split(",")):
                pause = silence(sec)
                signal = torch.cat((raw[a][:end_a], pause, raw[b][onset_b:], tail))
                for mode in modes:
                    yield measure("pause_sweep", [a, b], signal, mode=mode, condition=str(sec),
                                  boundaries=[end_a+len(pause)], gap=(end_a, end_a+len(pause)), guard=args.eos_hold_quanta * 16)


def summarize(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row["suite"], row["condition"], row["arm"], row["wake_mode"])].append(row)
    result = []
    for (suite, condition, arm, mode), group in buckets.items():
        by_turn = defaultdict(list)
        for row in group:
            for j, score in enumerate(row["stream_turn_scores"], 1):
                by_turn[j].append(score)
        def wer(scores):
            n = sum(s["words"] for s in scores)
            return sum(s["edits"] for s in scores) / n if n else None
        seconds = sum(r["silence_bins"] for r in group) / 50
        second = sum(r["second_half_words"] for r in group)
        metrics = dict(suite=suite, condition=condition, arm=arm, wake_mode=mode, n=len(group),
                       wer=wer([s for scores in by_turn.values() for s in scores]),
                       turn_wer={j: wer(scores) for j, scores in by_turn.items()})
        metrics["stream_wer"] = metrics["wer"]
        metrics["stream_turn_wer"] = metrics["turn_wer"]
        metrics["turn_wer"] = {j: wer([r["turn_scores"][j-1] for r in group
                                       if len(r["turn_scores"]) >= j]) for j in by_turn}
        for key in ("expected_turns", "delivered_turns", "missed_turns", "extra_turns", "missed_turn_deletions",
                    "delivered_turn_edits", "reference_words"):
            metrics[key] = sum(r[key] for r in group)
        metrics["delivered_turn_wer"] = metrics["delivered_turn_edits"]/metrics["reference_words"] if metrics["reference_words"] else None
        if "pass2_calls" in group[0]:
            for key in (*REVISION_COUNTS, "live_delivered_turn_edits", "live_stream_edits"):
                metrics[key] = sum(r[key] for r in group)
            for key in ("live_wake_in_gap_committed", "revised_gap_committed"):
                if key in group[0]:
                    metrics[key] = sum(r[key] for r in group)
            reasons = Counter()
            for r in group:
                reasons.update(r["pass2_fallback_counts"])
            metrics["pass2_fallback_counts"] = dict(reasons)
            metrics.update(revision_rates(metrics | dict(silence_bins=sum(r["silence_bins"] for r in group))))
            if second:
                metrics["live_post_pause_recovery_rate"] = sum(r["second_half_hits"] for r in group) / second
                metrics["revised_post_pause_recovery_rate"] = sum(r["revised_post_pause_hits"] for r in group) / second
        if seconds:
            word_seconds = sum(r["fwpm_bins"] for r in group) / 50
            idle = sum(r["idle_quanta"] for r in group)
            idle_seconds = sum(r["idle_bins"] for r in group) / 50
            quanta = sum(r["silence_quanta"] for r in group)
            wakes = sum(r["false_wakes"] for r in group)
            for kind in ("committed", "displayed"):
                metrics[f"full_gap_{kind}_fwpm"] = false_words_per_minute(sum(r[f"full_gap_{kind}"] for r in group), seconds)
                metrics[f"post_guard_{kind}_fwpm"] = false_words_per_minute(sum(r[f"{kind}_false_words"] for r in group), word_seconds)
            metrics.update(silence_sec=seconds, fwpm_sec=word_seconds, idle_sec=idle_seconds,
                           committed_fwpm=false_words_per_minute(sum(r["committed_false_words"] for r in group), word_seconds),
                           displayed_fwpm=false_words_per_minute(sum(r["displayed_false_words"] for r in group), word_seconds),
                           false_speaking_duty_cycle=(quanta-idle)/quanta if quanta else None,
                           false_wakes_per_idle_min=false_wakes_per_minute(wakes, idle_seconds),
                           false_wakes_per_min=false_wakes_per_minute(wakes, seconds))
        if arm == "rolling_controller" and suite in ("uncued_single", "midpause"):
            metrics.update(endpoint_metrics(group))
        if second:
            metrics["second_half_recall"] = sum(r["second_half_hits"] for r in group) / second
            metrics["post_pause_new_word_recall"] = metrics["second_half_recall"]
        if suite == "confidence":
            metrics.update(confidence_metrics([s for r in group for s in r["samples"]], metrics["reference_words"]))
        result.append(metrics)
    return result


def calibrate_ctc(train, days, intervals, decoder, args, *, historical_days=range(34), batch_size: int = 64):
    """Fit the deployed gate statistic using historical training windows only."""
    if not set(days) <= set(historical_days):
        raise ValueError("Calibration days must be historical")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    quiet, speech = [], []
    ids = train.indices(days)
    ranges = silence_donor_ranges(
        ((i, train.days[i], int(train.offsets[i+1] - train.offsets[i])) for i in ids), intervals)
    tails = {i: (start, end) for day in ranges.values() for i, start, end in day if start}
    k = args.ctc_min_frames
    use_batched = batch_size > 1 and hasattr(decoder, "activity_kth_batch")
    buckets: dict[int, list[tuple[torch.Tensor, int, bool]]] = defaultdict(list)

    def _flush_bucket(w_len: int) -> None:
        items = buckets.pop(w_len, None)
        if not items:
            return
        scores_b = decoder.activity_kth_batch(
            [it[0] for it in items], [it[1] for it in items], k
        )
        for (_, _, is_sp), sc in zip(items, scores_b, strict=True):
            (speech if is_sp else quiet).append(float(sc))

    def _enqueue_window(win: torch.Tensor, day_val: int, *, is_speech: bool) -> None:
        w_len = int(win.shape[0])
        bucket = buckets[w_len]
        bucket.append((win, day_val, is_speech))
        if len(bucket) >= batch_size:
            _flush_bucket(w_len)

    for i in ids:
        words = intervals.get(i)
        if not words:
            continue
        day_val = int(train.days[i])
        day_decoder = None if use_batched else decoder_for_day(decoder, day_val)
        raw = train.spikes(i).to(args.device)
        if i in tails:
            start, stop = tails[i]
            for end in range(start + 16, stop + 1, 16):
                win = raw[max(start, end-args.w_preroll):end]
                if use_batched:
                    _enqueue_window(win, day_val, is_speech=False)
                else:
                    scores = sorted(day_decoder.activity(win)[-32:], reverse=True)
                    quiet.append(scores[k-1] if len(scores) >= k else -1.)
        for end in range(16, len(raw) + 1, 16):
            if end <= words[0][0] // 20 - 10:
                is_sp = False
            elif any(start <= (end-16)*20 and end*20 <= stop for start, stop in words):
                is_sp = True
            else:
                continue
            win = raw[max(0, end-args.w_preroll):end]
            if use_batched:
                _enqueue_window(win, day_val, is_speech=is_sp)
            else:
                scores = sorted(day_decoder.activity(win)[-32:], reverse=True)
                (speech if is_sp else quiet).append(scores[k-1] if len(scores) >= k else -1.)

    if use_batched:
        for w_len in sorted(list(buckets)):
            _flush_bucket(w_len)
    if not quiet or not speech:
        raise ValueError("CTC calibration requires both quiet and active training windows")
    quiet, speech = np.sort(quiet), np.sort(speech)
    candidates = np.unique(np.clip(np.r_[0., .35, 1., np.nextafter(quiet, np.inf), speech], 0., 1.))
    def rates(threshold):
        return tuple(1 - np.searchsorted(x, threshold) / len(x) for x in (quiet, speech))
    fpr, sensitivity = rates(candidates)
    valid = fpr <= .01 + 1e-12
    if not valid.any():
        raise ValueError("No threshold meets the training false-positive constraint")
    best = np.argmax(np.where(valid, sensitivity-fpr, -np.inf))
    fixed_fpr, fixed_sensitivity = rates(.35)
    return dict(threshold=float(candidates[best]), fpr=float(fpr[best]), sensitivity=float(sensitivity[best]),
                fixed_threshold=.35, fixed_fpr=float(fixed_fpr), fixed_sensitivity=float(fixed_sensitivity),
                quiet_windows=len(quiet), active_windows=len(speech))


def session_quotas(val, day_ids, selected, iv, args):
    days = list(day_ids)
    quotas = {d: {} for d in days}
    available = {}
    for d, ids in day_ids.items():
        group = [i for i in ids if i in selected]
        order = np.random.default_rng([args.seed, d]).permutation(group).tolist()
        pool = silence_donor_ranges(((i, d, int(val.offsets[i+1]-val.offsets[i])) for i in ids), iv)
        available[d] = dict(
            chains=sum(len(group)//int(k) for k in args.chain_turns.split(",")),
            pause_sweep=sum(bool(iv.get(a) and iv.get(b)) for a,b in zip(order[::2], order[1::2])) if pool else 0,
            midpause=sum(len(iv.get(i) or []) >= 6 and len(iv[i]) == len(normalize(val.reference(i)).split())
                         for i in group) if pool else 0, pure_silence=int(bool(pool and group)))
    for suite, limit in (("chains", args.max_chains), ("pause_sweep", args.max_chains),
                         ("midpause", args.max_midpause_trials), ("pure_silence", args.max_silence_sessions)):
        if not limit:
            continue
        for d in days:
            quotas[d][suite] = 0
        for level in range(max((v[suite] for v in available.values()), default=0)):
            for d in days:
                if limit and level < available[d][suite]:
                    quotas[d][suite] += 1
                    limit -= 1
            if not limit:
                break
    return quotas


def new_scaler(kind, n_channels, prior):
    if kind == "none":
        return None
    if kind == "all_frame_ema":
        return AllFrameEMAScaler(n_channels, prior=prior)
    weights = (.53, .47) if n_channels == 256 else (.21, .37, .29, .13)
    return TurnGatedFixedMixScaler(n_channels, state_weights=weights, prior=prior)


def contained_gap_turn(turn, spans):
    return any(lo < turn["wake_bin"] <= turn["end_bin"] <= hi for lo, hi in spans)


def scaler_metrics(scaler):
    if scaler is None:
        return {}
    if isinstance(scaler, AllFrameEMAScaler):
        return dict(scaler_updates=scaler.frames_seen, scaler_class_bins={}, scaler_classes_active=[],
                    state_weights_source=None)
    names = ("word", "other") if len(scaler.weights) == 2 else ("pre", "word", "mid_pause", "post")
    bins = {name: sum(turn[k][0] for turn in scaler.history) for k, name in enumerate(names)}
    return dict(scaler_updates=scaler.n_completed, scaler_class_bins=dict(zip(names, scaler.class_bins.tolist(), strict=True)),
                scaler_classes_active=[k for k, n in bins.items() if n >= scaler.min_class_bins],
                state_weights_source="alignment_prior")


def gap_metrics(turns, pending, events, displays, trace, spans, length, threshold, *, next_onsets=None):
    """Event bins are right endpoints. A release must end inside the same gap as its wake."""
    mask = np.zeros(length // 16 * 16, bool)
    for lo, hi in spans:
        mask[lo:hi] = True
    def inside(end):
        return 0 < end <= len(mask) and bool(mask[end-1])
    gap_turns = [t for t in turns if contained_gap_turn(t, spans)]
    onsets = next_onsets if next_onsets is not None else [hi for _, hi in spans]
    spanning = sum(lo < t["wake_bin"] <= hi and t["end_bin"] > onset
                   for t in turns for (lo, hi), onset in zip(spans, onsets, strict=True))
    lead = sum(inside(t["wake_bin"]) for t in turns) - len(gap_turns) - spanning
    pending_count = sum(inside(a) for _, _, a in pending)
    n = int(mask.sum())
    live = sum(len(t["live_words"]) for t in gap_turns) + pending_count
    final = sum(len(t["words"]) for t in gap_turns) + pending_count
    wakes = sum(k == "wake" and inside(b) for k, b in events)
    arrivals = [a for t in turns for _, _, a in t["live_words"]] + [a for _, _, a in pending]
    active = np.repeat(np.array(trace["speaking"], dtype=bool), 16)
    decisions = trace.get("gate_fired", np.asarray(trace["gate"]) >= threshold)
    gates = np.asarray(decisions, dtype=bool)[mask[15::16]]
    return dict(gap_bins=n, gap_live_words=live, gap_final_words=final, gap_wakes=wakes,
                gap_displayed_words=sum(inside(b) for b in displays), gap_turns=len(gap_turns),
                gap_live_words_by_arrival=sum(inside(b) for b in arrivals), gap_spanning_turns_count=spanning, gap_to_user_preroll_turns_count=lead,
                listening_live_arrival_fwpm=false_words_per_minute(sum(inside(b) for b in arrivals), n/50),
                gap_words_appended_to_preceding_turn=sum(inside(a) for t in turns if not inside(t["wake_bin"])
                                                         for _, _, a in t["live_words"]),
                gap_speaking_bins=int(active[mask].sum()), gap_gate_samples=len(gates),
                gap_gate_above=int(gates.sum()), listening_sec=n / 50,
                listening_wakes=wakes, listening_wakes_per_min=false_wakes_per_minute(wakes, n/50),
                listening_false_wakes_per_min=false_wakes_per_minute(wakes, n/50),
                listening_speaking_duty_cycle=float(active[mask].mean()) if n else None,
                listening_fwpm=false_words_per_minute(live, n/50), listening_live_fwpm=false_words_per_minute(live, n/50),
                revised_listening_fwpm=false_words_per_minute(final, n/50), listening_revised_fwpm=false_words_per_minute(final, n/50))


def heard_word_counts(block, turns, pending):
    cues = [t for t in block.trials if not t.is_do_nothing]
    vocabulary = {t.cue_word for t in cues}
    def matches(word, start, stop):
        return any(t.cue_word == word and t.delay_bin <= stop and t.go_bin > start for t in cues)
    live = [w for t in turns for w in t["live_words"]] + pending
    spans = list(zip(block.trials, block.spans(), strict=True))
    exact = sum(any(t.cue_word == word and lo < arrival <= hi for t, (lo, hi) in spans)
                for word, _, arrival in live)
    window = sum(matches(w, a - 200, a) for w, _, a in live)
    revised = sum(matches(w, a - 200, a) for w, _, a in pending)
    for turn in turns:
        if turn.get("reviser_called") and turn.get("reviser_fallback_reason") is None:
            revised += sum(matches(w, turn["wake_bin"] - 200, turn["end_bin"]) for w, _, _ in turn["words"])
        else:
            revised += sum(matches(w, a - 200, a) for w, _, a in turn["words"])
    return dict(listening_exact_span_leak_count=exact, listening_window_4s_leak_count=window,
                listening_revised_window_4s_leak_count=revised,
                listening_vocab_word_count=sum(w in vocabulary for w, _, _ in live))


def replay_isolated(block, signal, decoder, args, mode, *, scaler=None, cued_signal=None):
    trace = dict(gate=[], speaking=[])
    length = len(signal)
    passive = block.behavior in ("listening", "reading")
    result = replay(torch.as_tensor(signal), decoder, args, mode, "rolling_controller", trace=trace,
                    scaler=scaler, partner_spans=[(0, length)] if passive else (), normalized_out=cued_signal,
                    allow_scaler_update=lambda wake, end: not passive and any(
                        not t.is_do_nothing and wake <= t.end_bin and end > t.go_bin for t in block.trials))
    turns, pending, events, displays, _ = result
    counts = gap_metrics(turns, pending, events, displays, trace, [(0, length)], length, args.ctc_thresh)
    live = [w for t in turns for w in t["live_words"]] + pending
    ends = np.arange(1, len(trace["gate"])+1)*16
    scores = np.asarray(trace["gate"])
    fired = np.asarray(trace["gate_fired"], dtype=bool)
    trials = []
    for t, (lo, hi) in zip(block.trials, block.spans(), strict=True):
        words = [w for w, _, a in live if lo < a <= hi]
        trial_mask = (ends > lo) & (ends <= hi)
        peak = scores[trial_mask]
        hits, totals = [], []
        for j in range(4):
            start = t.delay_bin + j*32
            section = fired[(ends > start) & (ends <= min(hi, start+32))]
            hits.append(int(section.sum()))
            totals.append(len(section))
        row = dict(cue_word=t.cue_word, peak=float(peak.max()) if len(peak) else None,
                   gate_fired=bool(fired[trial_mask].any()), profile_hits=hits, profile_n=totals,
                   emits=bool(words), hit=t.cue_word in words,
                   wakes=sum(k == "wake" and lo < b <= hi for k, b in events))
        if not passive and not t.is_do_nothing:
            # The control uses the same input that reached the live decoder.
            buf = signal if cued_signal is None else cued_signal[:len(trace["gate"])*16]
            clip = torch.as_tensor(buf[max(0, t.go_bin-50):t.end_bin+4])
            cued, *_ = replay(clip, decoder, args, mode, "cued")
            row["cued_exact"] = [w for w, _, _ in cued[0]["words"]] == [t.cue_word]
        trials.append(row)
    return dict(block_id=block.block_id, behavior=block.behavior, trials=trials,
                finalized_scaler_updates=getattr(scaler, "n_completed", None), **counts, **scaler_metrics(scaler),
                **(heard_word_counts(block, turns, pending) if passive else {}))


def isolated_summary(rows):
    trials = [t for r in rows for t in r["trials"]]
    words = [t for t in trials if t["cue_word"]]
    other = [t for t in trials if not t["cue_word"]]
    def fraction(values):
        return float(np.mean(values)) if len(values) else None
    def total(key):
        return sum(row[key] for row in rows)
    n = total("gap_bins")
    summary = dict(block_ids=[r["block_id"] for r in rows], word_trials=len(words), do_nothing_trials=len(other))
    if "scaler_updates" in rows[0]:
        bins = Counter()
        for r in rows:
            bins.update(r["scaler_class_bins"])
        summary.update(scaler_updates=total("scaler_updates"), scaler_class_bins=dict(bins),
                       scaler_classes_active=sorted({k for r in rows for k in r["scaler_classes_active"]}),
                       state_weights_source=rows[0]["state_weights_source"])
    if rows[0]["behavior"] in ("attempted", "mouthed"):
        return summary | dict(attempted_gate_fire_rate=fraction([t["gate_fired"] for t in words]),
                              attempted_do_nothing_fire_rate=fraction([t["gate_fired"] for t in other]),
                              attempted_do_nothing_wake_rate=fraction([t["wakes"] > 0 for t in other]),
                              attempted_cued_exact_acc=fraction([t["cued_exact"] for t in words]),
                              attempted_live_word_rate=fraction([t["emits"] for t in words]),
                              attempted_live_cue_hit_rate=fraction([t["hit"] for t in words]))
    hits = sum((np.asarray(t["profile_hits"]) for t in words), np.zeros(4, int))
    counts = sum((np.asarray(t["profile_n"]) for t in words), np.zeros(4, int))
    summary.update({k: total(k) for k in ("listening_exact_span_leak_count", "listening_window_4s_leak_count",
                                         "listening_revised_window_4s_leak_count", "listening_vocab_word_count")})
    return summary | dict(listening_fwpm=false_words_per_minute(total("gap_live_words"), n/50),
                          revised_listening_fwpm=false_words_per_minute(total("gap_final_words"), n/50),
                          gap_spanning_turns_count=total("gap_spanning_turns_count"),
                          gap_gate_fire_rate=total("gap_gate_above") / total("gap_gate_samples") if total("gap_gate_samples") else None,
                          listening_sec=n/50, listening_wakes=total("gap_wakes"),
                          listening_wakes_per_min=false_wakes_per_minute(total("gap_wakes"), n/50),
                          listening_live_fwpm=false_words_per_minute(total("gap_live_words"), n/50),
                          listening_revised_fwpm=false_words_per_minute(total("gap_final_words"), n/50),
                          listening_speaking_duty_cycle=total("gap_speaking_bins")/n if n else None,
                          listening_heard_word_leak_count=total("listening_window_4s_leak_count"),
                          revised_heard_word_leak_count=total("listening_revised_window_4s_leak_count"),
                          do_nothing_gate_fire_rate=fraction([t["gate_fired"] for t in other]),
                          listening_live_arrival_fwpm=false_words_per_minute(total("gap_live_words_by_arrival"), n/50),
                          listening_within_trial_gate_profile=[int(a)/int(b) if b else None for a, b in zip(hits, counts)],
                          profile_hits=hits.tolist(), profile_samples=counts.tolist())


def run_isolated(data, decoder, args):
    attempted = data["attempted"]
    out = []
    norms = list(kunz.SCALERS)
    if args.causal_scaler != "none":
        norms.append(args.causal_scaler)
    for norm in norms:
        adaptive = norm == args.causal_scaler
        for mode in args.wake_modes.split(","):
            for threshold_row, threshold in (("train_calibrated", args.ctc_thresh), ("fixed_035", .35)):
                settings = copy(args)
                settings.ctc_thresh = threshold
                peaks = []
                for behavior in ("attempted", "mouthed", "listening", "reading"):
                    if behavior not in data:
                        continue
                    blocks = data[behavior]
                    base = "past_block12" if adaptive else norm
                    inputs = kunz.normalized_blocks(blocks, attempted, base)
                    rows = []
                    for bid in sorted(blocks):
                        signal, source = inputs[bid]
                        scaler, cued_signal = None, None
                        if adaptive:
                            mu, sd = kunz.attempted_stats(attempted, "past_block12")
                            scaler = new_scaler(norm, 512, (mu, sd**2))
                            signal = blocks[bid].raw
                            cued_signal = np.empty(signal.shape, np.float32)
                        r = replay_isolated(blocks[bid], signal, decoder, settings, mode, scaler=scaler,
                                            cued_signal=cued_signal)
                        rows.append(r)
                        if behavior == "attempted":
                            peaks.extend(t["peak"] for t in r["trials"] if t["cue_word"] and t["peak"] is not None)
                        report = isolated_summary([r])
                        if behavior == "listening":
                            report["attempted_vs_listening_gate_auroc"] = confidence_metrics(
                                [(v, True) for v in peaks] + [(t["peak"], False) for t in r["trials"]
                                                             if t["cue_word"] and t["peak"] is not None])["auroc"]
                        report.update(source, finalized_scaler_updates=r["finalized_scaler_updates"], primary=(behavior == "listening" and bid == 15 and norm == "past_block12"
                                                       and threshold_row == "train_calibrated"))
                        out.append(dict(suite="passive_listening", behavior=behavior, wake_mode=mode, scaler=norm,
                                        threshold=threshold, threshold_row=threshold_row, scope="block", **report))
                    pooled = isolated_summary(rows)
                    if behavior in ("attempted", "mouthed"):
                        pooled["criteria"] = dict(min_word_gate=.9, max_do_nothing_gate=.1,
                                                  status="post_hoc" if behavior == "attempted" else "prespecified")
                        pooled["passes_gate_control"] = (pooled["attempted_gate_fire_rate"] is not None and
                            pooled["attempted_do_nothing_fire_rate"] is not None and
                            pooled["attempted_gate_fire_rate"] >= .9 and pooled["attempted_do_nothing_fire_rate"] <= .1)
                    elif behavior == "listening":
                        neg = [t["peak"] for r in rows for t in r["trials"] if t["cue_word"] and t["peak"] is not None]
                        pooled["attempted_vs_listening_gate_auroc"] = confidence_metrics(
                            [(v, True) for v in peaks] + [(v, False) for v in neg])["auroc"]
                    out.append(dict(suite="passive_listening", behavior=behavior, wake_mode=mode, scaler=norm,
                                    threshold=threshold, threshold_row=threshold_row, scope="pooled",
                                    uses_later_block_stats=any(v[1]["uses_later_block_stats"] for v in inputs.values()),
                                    **pooled))
    return out


def ordering_seeds(value):
    seeds = [int(s) for s in value.split(",")]
    if not seeds or len(seeds) != len(set(seeds)) or min(seeds) < 0:
        raise ValueError("Expected distinct nonnegative ordering seeds")
    return seeds


def snapped_bins(seconds):
    if not np.isfinite(seconds) or seconds < 0:
        raise ValueError("Gap duration must be finite and nonnegative")
    return max(1, round(seconds * 50 / 16)) * 16 if seconds else 0


def sequence_row(ids, refs, signals, onsets, pads, gaps, tail, decoder, args, mode, scaler=None,
                 *, playback=False):
    pieces, spans, boundaries, user_spans = [], [], [], []
    pos = 0
    for j, i in enumerate(ids):
        if j:
            boundaries.append(pos + onsets[i])
        user_spans.append((pos, pos + len(signals[i])))
        pieces.append(signals[i])
        pos += len(signals[i])
        if j < len(gaps):
            pieces.extend((pads[j], gaps[j]))
            pos += len(pads[j])
            spans.append((pos, pos+len(gaps[j])))
            pos += len(gaps[j])
    signal = torch.cat([*pieces, tail])
    trace = dict(gate=[], speaking=[])

    def user_release(wake, _end):
        return any(lo < wake <= hi for lo, hi in user_spans)

    turns, pending, events, displays, _ = replay(signal, decoder, args, mode, "rolling_controller",
                trace=trace, scaler=scaler, partner_spans=spans if playback else (),
                allow_scaler_update=user_release)
    references = [refs[i] for i in ids]
    row = dict(trial_ids=ids, gap_spans=spans, boundaries=boundaries, events=events, turns=turns, pending=pending,
               rollover_count=sum(kind == "rollover" for kind, _ in events))

    def ends_before_user(turn):
        return any(lo < turn["wake_bin"] <= hi and turn["end_bin"] <= onset
                   for (lo, hi), onset in zip(spans, boundaries, strict=True))

    extra, user_turns = [], []
    for turn in turns:
        (extra if ends_before_user(turn) else user_turns).append(turn)
    for key, prefix in (("words", ""), ("live_words", "live_")):
        records = [w for t in turns for w in t[key]] + pending
        score = delivered_scores(references, [t | {"words": t[key]} for t in user_turns], boundaries)
        score["delivered_turn_edits"] += sum(len(t[key]) for t in extra)
        row.update(expected_turns=len(ids), delivered_turns=len(turns), missed_turns=score["missed_turns"],
                   extra_turns=score["extra_turns"] + len(extra), reference_words=score["reference_words"])
        scores = score_stream(references, records)[0]
        row[prefix+"stream_edits"] = sum(t["edits"] for t in scores)
        row[prefix+"delivered_turn_edits"] = score["delivered_turn_edits"]
    row.update(scaler_metrics(scaler))
    row.update(gap_metrics(turns, pending, events, displays, trace, spans, len(signal), args.ctc_thresh,
                           next_onsets=boundaries))
    for name, (n, d, factor) in RATIOS.items():
        row[name] = factor * row[n] / row[d] if row[d] else None
    return row


def summarize_sequences(rows):
    summary = multi_seed_summary(rows)
    by_order = defaultdict(dict)
    for row in rows:
        key = row["suite"], row["wake_mode"], row["arm"], row["ordering_seed"]
        by_order[key][row["day"]] = dict(scaler_updates=row.get("scaler_updates", 0),
                                         scaler_class_bins=row.get("scaler_class_bins", {}),
                                         tx_only=row["tx_only"])
    for estimate in summary["estimates"]:
        group = estimate["suite"], estimate["wake_mode"], estimate["arm"]
        for seed, ordering in estimate["per_ordering"].items():
            sessions = by_order[(*group, seed)]
            bins = Counter()
            for session in sessions.values():
                bins.update(session["scaler_class_bins"])
            totals = dict(scaler_updates=sum(s["scaler_updates"] for s in sessions.values()),
                          scaler_class_bins=dict(bins), tx_only=any(s["tx_only"] for s in sessions.values()),
                          per_session=sessions)
            ordering.update(totals)
            if seed == "recorded":
                estimate.update(totals)
    return summary


def recorded_silence(ranges, signals, length, rng):
    if not length:
        return next(iter(signals.values()))[:0]
    if not ranges:
        raise ValueError("Requested gap or tail has no recorded same-session silence donor")
    pieces = []
    while length:
        i, lo, hi = ranges[int(rng.integers(len(ranges)))]
        take = min(length, hi-lo)
        start = int(rng.integers(lo, hi-take+1))
        pieces.append(signals[i][start:start+take])
        length -= take
    return torch.cat(pieces)


def summarize_source_segments(sequence):
    """Resample distinct recorded pieces, keeping all repeat exposures to a piece together."""
    groups = defaultdict(lambda: defaultdict(Counter))
    for r in sequence:
        if not r.get("source_exposure") or not r.get("primary", True):
            continue
        counts = groups[r["arm"], r["wake_mode"]]
        for key, value in r["source_exposure"].items():
            counts[key].update(value)
    result = []
    for (arm, mode), counts in groups.items():
        pieces = len(counts)
        trials = defaultdict(Counter)
        for key, value in counts.items():
            trials[key.rsplit("/", 1)[0]].update(value)
        counts = trials
        keys = sorted(counts)
        bins = np.array([counts[k]["bins"] for k in keys])
        draws = np.random.default_rng(20261204).integers(len(keys), size=(10000, len(keys)))
        rates = {}
        for metric in ("wakes", "live_arrivals", "live_words", "revised_words"):
            num = np.array([counts[k][metric] for k in keys])
            rates[metric+"_per_min"] = dict(pooled=3000*num.sum()/bins.sum(),
                segment_bootstrap_ci95=np.percentile(3000*num[draws].sum(1)/bins[draws].sum(1), [2.5,97.5]).tolist())
        result.append(dict(arm=arm, wake_mode=mode, unique_segments=pieces, source_trial_clusters=len(keys),
                           source_blocks_or_sessions=sorted({int(k.split("/")[0]) for k in keys}), **rates))
    return result


def source_exposure(row, uses):
    """Map counts to the original recorded piece at wake or pending arrival."""
    counts = defaultdict(Counter)
    ends, keys, starts = [], [], []
    for (lo, hi), pieces in zip(row["gap_spans"], uses, strict=True):
        for key, a, b in pieces:
            starts.append(lo)
            lo += b-a
            ends.append(lo)
            keys.append(key)
            counts[key]["bins"] += b-a
        if lo != hi:
            raise ValueError("Segment exposure does not sum to the paired gap duration")
    def add(end, name, n):
        i = int(np.searchsorted(ends, end))
        if i < len(ends) and starts[i] < end:
            counts[keys[i]][name] += n
    for kind, end in row["events"]:
        if kind == "wake":
            add(end, "wakes", 1)
    for turn in row["turns"]:
        if contained_gap_turn(turn, row["gap_spans"]):
            add(turn["wake_bin"], "live_words", len(turn["live_words"]))
            add(turn["wake_bin"], "revised_words", len(turn["words"]))
        for _, _, end in turn["live_words"]:
            add(end, "live_arrivals", 1)
    for _, _, end in row["pending"]:
        add(end, "live_arrivals", 1)
        add(end, "live_words", 1)
        add(end, "revised_words", 1)
    return dict(counts)


def within_recording_rows(data, decoder, args):
    """Pair same-day attempted word clips with whole, distinct same-day listening trials."""
    adaptive = args.causal_scaler != "none"
    speech, listen = data["attempted"], data["listening"]
    mu, sd = kunz.attempted_stats(speech, "past_block12")
    for sid, lid in ((12, 6), (19, 15)):
        block, partner = speech[sid], listen[lid]
        def signal(x):
            return torch.tensor(x if adaptive else kunz.standardize(x, (mu, sd)), dtype=torch.float32)
        ids = [i for i,t in enumerate(block.trials) if not t.is_do_nothing]
        spans = list(partner.spans())
        listen_ids = [i for i,t in enumerate(partner.trials) if not t.is_do_nothing]
        signals = {i: signal(block.clip(block.trials[i])) for i in ids}
        refs = {i: [block.trials[i].cue_word] for i in ids}
        onsets = {i: min(50, block.trials[i].go_bin) for i in ids}
        for seed in ordering_seeds(args.seeds):
            rng = np.random.default_rng([seed, sid])
            order = list(map(int, rng.permutation(ids)))
            others = list(map(int, rng.permutation(listen_ids)[:len(order)-1]))
            if len(others) != len(order)-1:
                raise ValueError("Too few distinct listening trials for within-recording comparison")
            gaps = [signal(partner.raw[slice(*spans[i])]) for i in others]
            empty = signals[ids[0]][:0]
            for mode in args.wake_modes.split(","):
                row = sequence_row(order, refs, signals, onsets, [empty]*len(gaps), gaps, empty,
                                   decoder, args, mode, new_scaler(args.causal_scaler, 512, (mu, sd**2)), playback=True)
                yield dict(suite="within_recording_turn_taking", wake_mode=mode, ordering_seed=seed,
                           attempted_block=sid, listening_block=lid, listening_trial_ids=others,
                           uses_later_block_stats=lid < 12, **row)


def recorded_order(val, days):
    ids = val.indices(days)
    group = getattr(val, "group", {})
    blocks = next((group[k][:] for k in ("block_num", "block") if k in group), getattr(val, "blocks", None))
    trials = next((group[k][:] for k in ("trial_num", "trial") if k in group), None)
    if trials is None and not group:
        trials = getattr(val, "trial_num", getattr(val, "trials", None))
        blocks = getattr(val, "block_num", blocks)
    if trials is None and isinstance(group, h5py.Group):
        # The v1 caches lack physical trial numbers. Later T12 sessions use the
        # original concatenated MAT row ordinal (the seed-42 validation permutation).
        # Within each recording block this gives the same order as a local MAT row.
        path = ROOT / "configs/paper1_recorded_val_order.json"
        table = json.loads(path.read_text()).get(val.signature(), {})
        if not table and group.file.attrs.get("synthetic", False):
            return sorted(ids), "cache_index"
        if any(str(i) not in table for i in ids):
            raise ValueError("Missing physical trial metadata for validation index")
        trials = {i: table[str(i)][1] for i in ids}
        if any(int(blocks[i]) != table[str(i)][0] for i in ids):
            raise ValueError("Recorded block differs from validation cache")
    if blocks is None or trials is None:
        return sorted(ids), "cache_index"
    keys = [(int(val.days[i]), int(blocks[i]), int(trials[i])) for i in ids]
    if len(set(keys)) != len(ids):
        raise ValueError("Duplicate recorded trial within session")
    return [i for _, i in sorted(zip(keys, ids))], "block_trial"


def day_prior(raw_file, val, day):
    group = raw_file[f"prior/{day}"]
    attrs = group.attrs
    source_day = attrs.get("max_source_day")
    if (attrs.get("prior_source_split") != "earlier_train_or_past_block"
            or not isinstance(source_day, (int, np.integer)) or not 0 <= source_day <= day
            or attrs.get("val_index_sha256") != val.signature()):
        raise ValueError("Invalid raw prior provenance for validation index or source day")
    if (source_day == day and "max_source_block" in attrs
            and attrs["max_source_block"] >= min(val.blocks[val.days == day])):
        raise ValueError("Raw prior includes a current or later validation block")
    mean, variance = (group[k][:] for k in ("mean", "variance"))
    if (mean.shape != (val.in_channels,) or variance.shape != mean.shape or
            not np.isfinite(mean).all() or not np.isfinite(variance).all() or (variance < 0).any()):
        raise ValueError("Invalid raw prior moments")
    return mean, variance


def sequence_rows(val, days, intervals, decoder, args, suites, data, raw_file):
    adaptive = args.causal_scaler != "none"
    if raw_file is not None and (raw_file.attrs.get("dataset") != val.dataset or
                                 raw_file.attrs.get("val_index_sha256") != val.signature() or
                                 raw_file.attrs.get("feature_space") != "raw"):
        raise ValueError("Raw validation export must match dataset, validation index and raw feature space")
    tx_only = raw_file is not None and raw_file.attrs.get("raw_input_kind") == "reconstructed_tx_only"
    seeds = ordering_seeds(args.seeds)
    sources = {}
    if "listening_splice_4arm" in suites:
        for arm in SPLICE_ARMS[1:]:
            blocks = data["attempted" if arm == SPLICE_ARMS[-1] else "listening"]
            if adaptive:
                signals = {b: v.raw for b, v in blocks.items()}
                if tx_only:
                    signals = {b: np.concatenate((v[:, :256], np.zeros_like(v[:, 256:])), axis=1)
                               for b, v in signals.items()}
            else:
                signals = {b: v[0] for b, v in kunz.normalized_blocks(blocks, data["attempted"], "past_block12").items()}
            sources[arm] = list(kunz.splice_segments(blocks, signals, arm, snapped_bins(args.listening_turn_sec)))

    chronological, order_key = recorded_order(val, days)
    for ordering in ["recorded", *seeds]:
        pools = {arm: kunz.SegmentPool(src, np.random.default_rng([args.seed, j])) for j, (arm, src) in enumerate(sources.items())}
        for day in sorted(days):
            day_decoder = decoder_for_day(decoder, day)
            ids = [i for i in chronological if val.days[i] == day]
            if ordering != "recorded":
                ids = list(map(int, np.random.default_rng([ordering, day]).permutation(ids)))
            prior = None
            if adaptive:
                signals = {i: torch.tensor(raw_file[f"val/{i}"][:], dtype=torch.float32) for i in ids}
                if any(tuple(x.shape) != (val.offsets[i+1]-val.offsets[i], val.in_channels) for i, x in signals.items()):
                    raise ValueError("Raw validation trial shape differs from cache")
                prior = day_prior(raw_file, val, day)
            else:
                signals = {i: val.spikes(i).cpu() for i in ids}
                if tx_only:
                    # Match the reconstructed arm's modality and channel availability.
                    for i in ids:
                        signals[i] = signals[i].clone()
                        signals[i][:, 256:] = 0
                        signals[i][:, :256][:, ~raw_file[f"val/{i}"].attrs["valid_tx_channels"]] = 0
            ranges = silence_donor_ranges(((i, day, len(signals[i])) for i in sorted(ids)), intervals).get(day, [])
            refs = {i: normalize(val.reference(i)).split() for i in ids}
            onsets = {i: int(intervals[i][0][0])//20 if intervals.get(i) else 0 for i in ids}
            for suite in sorted(suites):
                splice = suite == "listening_splice_4arm"
                gap = snapped_bins(args.listening_turn_sec if splice else args.full_seq_gap_sec)
                if splice and not gap:
                    raise ValueError("Splice requires a positive gap")
                rng = np.random.default_rng([args.seed, day, 19])
                def silence(n):
                    return recorded_silence(ranges, signals, n, rng)
                pads = []
                for i in ids[:-1]:
                    post = len(signals[i]) - math.ceil(intervals[i][-1][1]/20) if intervals.get(i) else 0
                    pads.append(silence(max(0, args.eos_hold_quanta*16-post) if splice else 0))
                baseline = [] if splice else [silence(gap) for _ in ids[:-1]]
                if splice and len(ids) > 1:
                    pieces = (part for i, lo, hi in ranges for part in
                              kunz.quantum_segments(f"{day}/{i}", lo, hi, signals[i].numpy()))
                    pools[SPLICE_ARMS[0]] = kunz.SegmentPool(pieces, np.random.default_rng([args.seed, day, 23]))
                tail = silence(round(args.tail_sec*50))
                for arm in SPLICE_ARMS if splice else SPLICE_ARMS[:1]:
                    gaps, uses = baseline, []
                    if splice and len(ids) > 1:
                        gaps = []
                        for _ in ids[:-1]:
                            segment, offsets = pools[arm].take(gap)
                            gaps.append(torch.tensor(segment, dtype=torch.float32))
                            uses.append(offsets)
                    for mode in args.wake_modes.split(","):
                        row = sequence_row(ids, refs, signals, onsets, pads, gaps, tail, day_decoder, args, mode,
                                           new_scaler(args.causal_scaler, val.in_channels, prior), playback=splice)
                        yield dict(suite=suite, arm=arm, day=int(day), wake_mode=mode, ordering_seed=ordering,
                                   primary=ordering == "recorded", order_key=order_key,
                                   tx_only=tx_only,
                                   source_exposure=source_exposure(row, uses) if uses else {},
                                   gap_segment_uses=uses, gap_internal_joins=sum(len(parts)-1 for parts in uses),
                                   segment_counts_through_session=dict(pools[arm].counts) if uses else {},
                                   gap_piece_bins=16 if splice and arm in (SPLICE_ARMS[0], SPLICE_ARMS[3]) else None,
                                   gap_scaler=("raw" if adaptive else "past_block12") if arm != SPLICE_ARMS[0] else "same_session",
                                   uses_later_block_stats=bool(arm != SPLICE_ARMS[0] and uses and not adaptive and any(
                                       key.startswith("6/") for gap_uses in uses for key, _, _ in gap_uses)),
                                   **row)


@torch.inference_mode()
def run(args):
    if not args.val_only:
        raise ValueError("--val-only required")
    validate_quiet_tail(args.quiet_tail_quanta, args.eos_hold_quanta)
    if not set(args.wake_modes.split(",")) <= set(WAKE_MODES):
        raise ValueError("Unknown wake mode")
    suites = set(args.suites.split(","))
    if not suites <= set(SUITES) | EXTENDED_SUITES:
        raise ValueError("Unknown suite")
    if (min(args.max_trials, args.max_chains, args.max_midpause_trials, args.max_silence_sessions) < 0 or args.tail_sec < 0 or args.pure_silence_sec <= 0 or args.max_tokens < 1
            or any(int(k) < 2 for k in args.chain_turns.split(","))
            or any(float(s) < 0 for s in (args.inter_turn_pauses_sec + "," + args.midpause_sec).split(","))):
        raise ValueError("Invalid stream length or trial limit")
    extended = suites & EXTENDED_SUITES
    listen = bool(suites & {"passive_listening", "listening_splice_4arm"})
    if listen and not (args.listening_mat and args.attempted_mat):
        raise ValueError("Listening suites require --listening-mat and --attempted-mat")
    if suites & SEQUENCE_SUITES and (args.days is not None or args.max_trials):
        raise ValueError("Audited continuous suites use the complete historical cohort")
    if args.causal_scaler != "none" and (suites - EXTENDED_SUITES or (suites & SEQUENCE_SUITES and not args.raw_val_h5)):
        raise ValueError("Adaptive scaling requires raw continuous input. Sequence suites require --raw-val-h5")
    revising = getattr(args, "reviser_ckpt_dir", None) is not None
    rng = np.random.default_rng(args.seed)
    info = fd.read_run_info(args.checkpoint_dir)
    args.flush_bins = max(0, round(info.get("settings", {}).get("final_flush_pad_ms", 480.) / 20))
    checkpoint, sha = fd.load_checkpoint(args.checkpoint_dir / args.checkpoint_file)
    manifest = checkpoint["manifest"]
    all_days = manifest.get("future") == []
    if args.all_days and not all_days:
        raise ValueError("--all-days requires an all-days checkpoint")
    max_day = align.HISTORICAL_MAX_DAY.get((info["dataset"], info["in_channels"]))
    if (max_day is None or info.get("lookahead_bins") != 0
            or info.get("manifest") != manifest or info.get("config") != checkpoint.get("config")
            or (not all_days and not set(manifest["past"]) <= set(range(max_day + 1)))):
        raise ValueError("Expected a historical zero-lookahead checkpoint")
    if listen and info["in_channels"] != 512:
        raise ValueError("Listening suites require a T15 checkpoint")
    with ExitStack() as files:
        f = files.enter_context(h5py.File(args.cache, "r"))
        raw_file = files.enter_context(h5py.File(args.raw_val_h5, "r")) if args.raw_val_h5 and args.causal_scaler != "none" else None
        if (raw_file is not None and info["in_channels"] == 512
                and raw_file.attrs.get("raw_input_kind") == "reconstructed_tx_only"):
            raise ValueError("A 512-channel checkpoint requires both TX and SBP for adaptive replay. "
                             "The raw validation export is reconstructed_tx_only.")
        model, tokenizer = cw.load_causal_model(args.checkpoint_dir)
        cw.restore(model, checkpoint["model"])
        model.configure("zero_shot", adapt_augment="off")
        model.to(args.device).eval()
        if model.prefix_sink_bins + 1488 > 1492:
            raise ValueError("Context exceeds positional limit")
        decoder = Decoder(model, tokenizer, args)
        train, val = (fd.CacheSplit(f, key, allow_test=False) for key in ("train", "val"))
        if (train.dataset, train.in_channels) != (info["dataset"], info["in_channels"]):
            raise ValueError("Cache dataset or channel count differs from checkpoint")
        fd.verify_manifest(train, val, manifest)
        intervals, meta = align.load_and_verify_alignments(args.alignments, manifest, split_objs={"train": train, "val": val})
        provenance = dict(checkpoint_sha256=sha, cache_sha256=align.file_sha256(args.cache),
                          alignment_sha256=meta["npz_sha256"], quiet_tail_quanta=args.quiet_tail_quanta)
        if revising:
            # Resolve dataset defaults per run, including when a caller reuses its parsed options.
            args = argparse.Namespace(**vars(args))
            if args.reviser_min_lead_bins is None:
                args.reviser_min_lead_bins = {512: 112, 256: 16}[int(info["in_channels"])]
            if args.w_reviser_preroll is None:
                args.w_reviser_preroll = args.w_preroll
            decoder.reviser = TurnReviser(args, manifest, info)
            provenance["reviser_checkpoint_sha256"] = decoder.reviser.sha256
            provenance["reviser_settings"] = {k: str(v) if isinstance(v, Path) else v
                                              for k, v in vars(args).items() if "reviser" in k}
            provenance["reviser_settings"]["max_tokens"] = args.max_tokens
        if args.calibrate_ctc_on_train or extended:
            calibration = calibrate_ctc(train, manifest["past"], intervals["train"], decoder, args,
                                        historical_days=manifest["past"])
            args.ctc_thresh = calibration["threshold"]
            provenance["ctc_calibration"] = calibration
            print(json.dumps(calibration), flush=True)
        if extended:
            provenance["continuous_protocol"] = dict(
                ordering_seeds=ordering_seeds(args.seeds), primary_order="recorded", session_blocked=True,
                state_weights_source="alignment_prior" if args.causal_scaler == "turn_gated_fixed_mix" else None,
                full_seq_gap_bins=snapped_bins(args.full_seq_gap_sec), listening_gap_bins=snapped_bins(args.listening_turn_sec),
                wake_modes=args.wake_modes.split(","), primary_threshold=args.ctc_thresh, sensitivity_threshold=.35,
                causal_scaler=args.causal_scaler, primary_listening_block=15, primary_stats_block=12,
                min_word_gate=.90, max_do_nothing_gate=.10, bootstrap_unit="session", bootstrap_draws=10000,
            )
        days = sorted(set(manifest["past"]) & set(val.days.tolist())) if args.days is None else sorted(set(map(int, args.days.split(","))))
        if not set(days) <= set(val.days.tolist()):
            raise ValueError("Requested day is absent from validation")
        future_days = sorted(set(days) - set(manifest["past"]))
        provenance["validation_days"] = days
        if future_days and args.frozen_aligner_ckpt:
            from eval_causal_future_recal import FrozenAligner
            aligner = FrozenAligner(args.frozen_aligner_ckpt, manifest, train, args.device)
            provenance["future_aligner_sha256"] = aligner.meta["sha256"]
            for day in future_days:
                times, _ = aligner.intervals([], day, 0, val, val.indices([day]), 8, "val")
                intervals["val"].update(times)
        provenance["unaligned_validation_days"] = future_days if not args.frozen_aligner_ckpt else []
        days = rng.permutation(days).tolist()
        day_ids = {d: val.indices([d]) for d in days}
        # Select one trial per session per round before enforcing the overall trial cap.
        ordered = [i for batch in zip_longest(*day_ids.values()) for i in batch if i is not None]
        selected = set(ordered[:args.max_trials] if args.max_trials else ordered)
        rows = []
        quotas = session_quotas(val, day_ids, selected, intervals["val"], args) if suites & set(SUITES) else {}
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "trials.jsonl").open("w") as out:
            isolated, sequence, within, data = [], [], [], {}
            if listen:
                provenance["listening_provenance"] = {}
                for behavior in ("attempted", "listening", "mouthed", "reading"):
                    path = getattr(args, behavior + "_mat")
                    if path:
                        data[behavior] = kunz.load_blocks(path, behavior)
                        provenance["listening_provenance"][behavior] = dict(file=path.name, sha256=align.file_sha256(path))
                isolated = run_isolated(data, decoder, args)
                for row in isolated:
                    out.write(json.dumps(row | provenance, allow_nan=False) + "\n")
            if "listening_splice_4arm" in suites:
                for row in within_recording_rows(data, decoder, args):
                    out.write(json.dumps(row | provenance, allow_nan=False) + "\n")
                    within.append({k: v for k, v in row.items() if k not in ("turns", "pending", "events")})
            if suites & SEQUENCE_SUITES:
                if raw_file is not None:
                    provenance["raw_val_sha256"] = align.file_sha256(args.raw_val_h5)
                    provenance["raw_input_kind"] = raw_file.attrs.get("raw_input_kind", "native_20ms")
                plans = [(args, raw_file, suites & SEQUENCE_SUITES)]
                if raw_file is not None and "full_seq" in suites:
                    released = copy(args)
                    released.causal_scaler = "none"
                    plans.append((released, raw_file, {"full_seq"}))
                for settings, source, tasks in plans:
                    for row in sequence_rows(val, days, intervals["val"], decoder, settings, tasks, data, source):
                        row["input_scaler"] = settings.causal_scaler
                        if settings is not args:
                            row["suite"] = "full_seq_released"
                        out.write(json.dumps(row | provenance, allow_nan=False) + "\n")
                        sequence.append({k: v for k, v in row.items() if k not in (
                            "events", "turns", "pending", "gap_segment_uses", "segment_counts_through_session")})
            for day in sorted(set(val.days[list(selected)])) if suites & set(SUITES) else ():
                ids = val.indices([day])
                for row in evaluate_day(val, ids, [i for i in ids if i in selected], intervals["val"],
                                        decoder, args, suites, rng, quotas=quotas[day]):
                    out.write(json.dumps(row | provenance, allow_nan=False) + "\n")
                    rows.append(row)
    settings = {k: v for k, v in vars(args).items() if revising or "reviser" not in k}
    if not extended:
        for key in ("seeds","full_seq_gap_sec","listening_turn_sec","causal_scaler","raw_val_h5",
                    *(f"{behavior}_mat" for behavior in kunz.BLOCKS)):
            settings.pop(key, None)
    result = dict(**provenance, settings=settings, n_selected=len(selected), metrics=summarize(rows),
                  pause_sweep_pooled=summarize([r | dict(condition="all") for r in rows if r["suite"] == "pause_sweep"]),
                  suite_counts={suite: sum(row["suite"] == suite for row in rows) for suite in sorted(suites)},
                  scoring=dict(wer="Word edits divided by reference words, pooled across streams.",
                               turn_wer="Delivered-turn edits per reference word in each turn position.",
                               stream_turn_wer="Stream alignment partitioned by reference turn. Insertions attach left.",
                               committed_fwpm="Surviving words first displayed during guarded silence, per guarded minute.",
                               displayed_fwpm="All display arrivals during guarded silence, per guarded minute.",
                               confidence="Confidence at first display for surviving words. Reference coverage counts correct retained words per reference word.",
                               delivered_turn_wer="Score finalized releases in reference time windows, charging deletions for missing releases and insertions for extra releases.",
                               endpoint="First self-endpoint at or after the aligned last word end.",
                               naive_no_reset="Sliding 1488-bin input with a persistent decoding policy.",
                               tail="Same-day pre-speech segments, with post-speech fallback on days lacking pre-speech donors."))
    if extended:
        result["multi_seed_summary"] = summarize_sequences(sequence)
        result["passive_listening"] = isolated
        result["scoring"].update(
            splice_source="Rest uses only inter-trial intervals. Arm B joins intact inter-trial rest intervals when the gap exceeds a recorded rest. Arm C uses one uninterrupted listening window starting at a heard cue, including native inter-trial timing. Both use block 15 and prepared-input statistics from block 12.",
            inference_unit="Sessions condition on the recorded gap sources and this training seed. Ordering seeds share all trials.",
            attempted_live_word_rate="Fraction of attempted word trials with a surviving live word by arrival time.",
            heard_word_leak_count="Count each surviving word once if a matching delay-to-go stimulus overlaps the four-second lookback. Finalized revised text uses the wake-to-end interval plus four seconds before wake.",
            gate_profile="Four consecutive 32-bin windows from heard-cue onset, truncated at the next trial. DO_NOTHING trials have a separate rate.",
            listening_live_arrival_fwpm="Primary live rate. Count surviving live words by first arrival inside a gap, including pending words.",
            listening_fwpm="Live words from releases contained in one gap plus pending arrivals in a gap, divided by gap minutes.",
            adaptive_playback="After a user wake and a live-word endpoint, the fixed-mix updater uses the turn window with scheduled playback frames removed. The decoder receives no cue.",
            source_uncertainty="Source intervals keep all pieces and repeated exposures from each original trial together. The isolated recording covers one date.",
        )
        result["within_recording_turn_taking"] = within
        result["source_segment_summary"] = summarize_source_segments(sequence)
        for name in extended | ({"passive_listening"} if listen else set()):
            result["suite_counts"][name] = sum(r["suite"] == name for r in sequence + isolated)
    if revising:
        result["scoring"].update(
            pass2_word_revision_rate="Word edit distance from live to final text per live word in released turns.",
            pass2_turns_revised_frac="Released turns with changed text divided by all released turns.",
            pass2_correct_broken="Previously correct reference words lost in delivered-turn alignment.",
            pass2_wrong_fixed="Newly correct reference words in delivered-turn alignment.",
            live_wake_in_gap_committed_fwpm="Live words in released turns that woke in the gap, plus pending words first displayed in the gap, per full gap minute.",
            revised_gap_committed_fwpm="Final words in released turns that woke in the gap, plus pending words first displayed in the gap, per full gap minute.",
        )
    (args.out / "summary.json").write_text(json.dumps(result, default=str, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
