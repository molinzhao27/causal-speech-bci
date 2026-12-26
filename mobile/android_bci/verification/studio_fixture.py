"""Exercise the Studio controller with a synthetic, signal-dependent CTC head."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]
import export_demo_conversation_pack as demo
import sirloin_reference as live

CAPACITY = 1024


@torch.no_grad()
def model_for_gate(seed):
    model, tokens = live.make_model(seed=seed, capacity=CAPACITY, day_ids=(3, 8))
    # The first U-Net skip exposes a high positive pulse in channel 0 to
    # adapter CTC. Background activity in other channels cannot wake it.
    for param in model.day_input.parameters():
        param.zero_()
    for op in model.adapter.modules():
        if isinstance(op, torch.nn.Conv1d):
            op.weight.zero_()
            if op.bias is not None:
                op.bias.zero_()
    for stage in (model.adapter.down[0], model.adapter.refine[-1]):
        for i in (0, 4):
            stage[i].weight[0, 0, -1] = 1
    model.adapter.project.weight[0, 0, 0] = 1
    head = model.ctc_head[1]
    head.weight.zero_()
    head.bias.zero_()
    # Separate classes by enough that both softmax tails round to the
    # same FP32 bit pattern even across GPU reduction orders. The SIRLOIN
    # cases independently check nonsaturated CTC values and blank winners.
    head.bias[0] = 32.0
    head.weight[1, 0] = 9.0
    # Exactly one stable lexical proposal then WAIT, so only CTC inactivity
    # (never a forced EOS) can release it. The wake signal still comes from
    # the exported network and the actual FP16 recording.
    dec = model.whisper.model.decoder
    for layer in dec.layers:
        for param in layer.parameters():
            param.zero_()
    dec.embed_tokens.weight.zero_()
    dec.embed_positions.weight.zero_()
    dec.embed_tokens.weight[4, 0] = 2.0
    dec.embed_tokens.weight[tokens["wait_id"], 1] = 2.0
    dec.embed_positions.weight[1, 0] = 2.0
    dec.embed_positions.weight[2, 1] = 6.0
    vocab = tokens["tokenizer"]["model"]["vocab"]
    vocab["Ġyes"] = vocab.pop("v4")
    return model, tokens


def recording(n):
    data = np.zeros((n, 512), "<f2")
    data[:, 1] = 0.125
    return data


def clips(index):
    pack = demo.Pack(index)
    pack.index.update(is_architecture_stub=True, isolated={"stats_behavior": "attempted", "stats_blocks": [12]})
    date = "2024.05.01"
    # Each tail would independently wake Studio if trimming were skipped.
    # The middle donor becomes shorter than one quantum and is discarded.
    pieces, ranges = [], []
    for i, n in enumerate((104, 49, 120)):
        x = recording(n)
        x[-40:, 0] = 1
        pieces.append(x)
        ranges.append(demo.segment(i, 2, 0, n))
    pack.add("pause-3", "silence", 3, date, np.concatenate(pieces), ranges)
    pack.add("isolated-rest", "silence", -1, demo.DATE, recording(128), [demo.segment(i, 15, 0, 64) for i in (0, 1)])
    pack.add(
        "isolated-listen",
        "listening",
        -1,
        demo.DATE,
        recording(79),
        [demo.segment(2, 15, 0, 79)],
        [demo.word("listen", 16, 60)],
    )
    lone = recording(50 * 16)
    for t in (8, 24):
        # Cancel the causal Gaussian tail on the next sample. The trailing
        # 32-bin window has two hits at exactly one arrival.
        lone[t : t + 2, 0] = (4, -8)
    pack.add("val-0", "speech", 3, date, lone, [demo.segment(0, 2, 0, len(lone))], [demo.word("yes", 8, 25)])
    # Continue past a complete live window and then include a quiet tail.
    long = recording(CAPACITY + 32 + 26 * 16)
    long[: CAPACITY + 32, 0] = 1
    pack.add(
        "val-1",
        "speech",
        8,
        "2024.05.08",
        long,
        [demo.segment(1, 2, 0, len(long))],
        [demo.word("yes", 0, CAPACITY + 32)],
    )
    pack.index["sequences"] = [{"id": c["id"], "blocks": [{"clip": c["id"]}]} for c in pack.clips]
    return pack


def playback(clip, data):
    if clip["kind"] != "silence" or clip["day"] == -1 or len(clip["segments"]) == 1:
        return data
    pieces = []
    offset = 0
    for segment in clip["segments"]:
        length = segment["bins"] - 40
        if length >= 16:
            pieces.append(data[offset : offset + length])
        offset += segment["bins"]
    # ConversationBlock keeps the timeline duration of the original clip.
    # Only its source ranges change. A quantum may span a donor or loop seam.
    source = np.concatenate(pieces)
    return source[np.arange(clip["bins"]) % len(source)]


def _trace(clip, scores):
    # ConversationGate with the one-word WAIT-only hypothesis verified below.
    active = wakes = inactive = rollovers = encoded = 0
    speaking = False
    arrivals = []
    for start in range(0, len(scores), 16):
        end = min(start + 16, len(scores))
        score = scores[max(0, end - 32) : end].topk(2).values[1]
        fired = score.item() >= 0.35
        woke = fired and not speaking
        rolled = False
        hold = 0
        encoded = encoded + end - start if speaking else min(encoded + end - start, 144)
        endpoint, goal, text = "", 0, ""
        if speaking or fired:
            wakes += int(not speaking)
            active += int(fired)
            speaking = True
            text = "yes"
            inactive = 0 if fired else inactive + 1
            hold = inactive
            if inactive:
                goal = 48 if active == 1 else 24
                if inactive == goal:
                    speaking = False
                    endpoint = "quiet"
                    active = inactive = 0
            if speaking and encoded >= CAPACITY:
                rolled = True
                rollovers += 1
                encoded = 12 * 16
        arrivals.append(
            {
                "awake": speaking,
                "hold_goal": goal,
                "endpoint": endpoint,
                "text": text,
                "hold": hold,
                "stable": int(bool(text) and rollovers > 0),
                "woke": woke,
                "rolled": rolled,
                "refreshed": False,
                "score": score.item(),
                "score_bits": int(score.numpy().view("<u4")),
            }
        )
    if clip["kind"] != "speech" and wakes:
        raise ValueError("Synthetic control triggered CTC")
    if clip["kind"] == "speech" and (wakes != 1 or arrivals[-1]["endpoint"] != "quiet"):
        raise ValueError(f"Unstable Studio speech fixture {clip['id']}")
    return {
        "id": clip["id"],
        "effective_bins": len(scores),
        "wakes": wakes,
        "rollovers": rollovers,
        "live_text": "yes" if wakes else "",
        "rescored_text": "yes" if wakes else "",
        "arrivals": arrivals,
    }


@torch.inference_mode()
def generate(root, seed, *, val_only):
    if not val_only:
        raise ValueError("Expected --val-only")
    model, tokens = model_for_gate(seed)
    pack = clips("0" * 64)
    index = hashlib.sha256(pack.payload).hexdigest()
    pack.index["val_index_sha256"] = index
    corpus = pack.write(root)
    provenance = {
        "split": "val",
        "val_index_sha256": index,
        "checkpoint_sha256": live.fett.model_fingerprint(model),
        "is_architecture_stub": True,
        "fixture_arch": "tiny",
        "fixture_seed": seed,
    }
    manifest = live.metal.export_pack(model, tokens, provenance, root / "pack", quant="fp16", val_only=val_only)
    enc, dec, seeds, positions = live.prepare(model, manifest, val_only=val_only)
    rows, arrays = [], {}
    samples = np.frombuffer(pack.payload, "<f2").reshape(-1, 512)
    for i, clip in enumerate(corpus["clips"]):
        offset = clip["offset_bins"]
        x = playback(clip, samples[offset : offset + clip["bins"]])
        raw = torch.from_numpy(x.astype("f4"))
        valid = torch.ones(1, 1, 1, len(raw))
        neural = enc.frontend(raw[None], valid, *live.ref.day_parameters(model, enc, clip["day"]))
        scores = 1 - enc.ctc_head(neural).softmax(-1)[0, :, 0]
        arrays[f"clip_{i}_ctc_nonblank"] = scores.numpy()
        rows.append(_trace(clip, scores))
        if clip["kind"] == "speech":
            _, _, cross = live.ref.encode(model, enc, seeds, raw[:32], clip["day"])
            runtime = live.ref.TorchLogits(dec, positions, cross)
            runtime.fp16_classification = True
            for ids, expected in (([], 4), ([4], tokens["wait_id"])):
                logits = torch.from_numpy(runtime.prefill(tokens["prefix_tokens"] + ids)).float()
                if int(logits.argmax()) != expected or logits.softmax(0)[expected] < 0.99:
                    raise ValueError("Expected confident lone word then WAIT")
    if rows[-2]["arrivals"][-1]["hold_goal"] != 48 or rows[-1]["rollovers"] < 1:
        raise ValueError("Missing lone-word or rollover coverage")
    return corpus, {"split": "val", "val_index_sha256": index, "clips": rows, "sequences": rows}, arrays
