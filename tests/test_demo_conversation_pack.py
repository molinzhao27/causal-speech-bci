import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import export_demo_conversation_pack as demo  # noqa: E402


@pytest.fixture()
def sample(tmp_path):
    folder = tmp_path / "Resources"
    (folder / "Spikes").mkdir(parents=True)
    features = np.random.default_rng(6).normal(size=(300, 512)).astype("<f2")
    features.tofile(folder / "Spikes/trial_9.bin")
    days = [1] * 10
    blocks = [4] * 10
    offsets = list(range(10)) + [309]
    signature = hashlib.sha256(np.asarray(days + blocks + offsets, "<i8").tobytes()).hexdigest()
    metadata = dict(schema_version=2, max_day=33, bin_ms=20, chunk_bins=16, val_index_sha256=signature,
                    split="val", trials=[dict(trial_id=9, day=1, bins=300, ref="two words",
                    spikes_file="Spikes/trial_9.bin", word_intervals_ms=[[2200, 2500], [2900, 3500]])])
    (folder / "iphone_benchmark_bundle.json").write_text(json.dumps(metadata))
    args = demo.parser().parse_args(["--val-only", "--data-root", str(tmp_path), "--resources", str(folder),
                                     "--out", str(tmp_path / "export")])
    return args, features, metadata, (days, blocks, offsets)


def make_cache(sample):
    args, features, _, (days, blocks, offsets) = sample
    path = args.data_root / "t15_b2t25_cache.h5"
    with h5py.File(path, "w") as f:
        f.attrs["dataset"] = "brandman_2024_text"
        # A dangling link makes an accidental read fail.
        f["test"] = h5py.SoftLink("/forbidden")
        g = f.create_group("val")
        g["spikes"] = np.vstack((np.zeros((9, 512)), features))
        g["day_idx"], g["block"], g["offsets"] = days, blocks, offsets
        g["day"] = [b"[2023, 8, 13]"] * 10
        g["sentence"] = [b"two words"] * 10
    return path


@pytest.mark.parametrize("argv", [[], ["--val"], ["--test"], ["--val-only", "--allow-test"],
                                  ["--val-only", "--split", "test"]])
def test_cli_refuses_anything_but_val(argv):
    with pytest.raises(SystemExit):
        demo.parser().parse_args(argv)


@pytest.mark.parametrize("change", ["val_only", "split", "bundle", "trial", "path", "index", "channels",
                                    "cache", "redirect"])
def test_fail_closed_before_publish(sample, change):
    args, _, metadata, _ = sample
    path = make_cache(sample)
    if change == "val_only":
        args.val_only = False
    elif change == "split":
        args.split = "test"
    elif change == "bundle":
        metadata["split"] = "test"
    elif change == "trial":
        metadata["trials"][0]["split"] = "test"
    elif change == "path":
        metadata["trials"][0]["spikes_file"] = "../test/trial_9.bin"
    elif change == "index":
        metadata["val_index_sha256"] = "a" * 64
    else:
        with h5py.File(path, "a") as f:
            if change == "cache":
                f["val"].attrs["split"] = "test"
            elif change == "redirect":
                del f["val"]
                f["val"] = h5py.SoftLink("/test")
            else:
                del f["val/spikes"]
                f["val/spikes"] = np.zeros((309, 256))
    (args.resources / "iphone_benchmark_bundle.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        demo.export(args)
    assert not args.out.exists()


@pytest.mark.parametrize("change", [None, "scope", "index", "checksum", "trial", "duration",
                                    "offset", "validity", "days"])
def test_only_verified_same_day_validation_leads_are_used(sample, change):
    args, features, meta, (days, _, offsets) = sample
    make_cache(sample)
    args.alignments = args.data_root / "historical.npz"
    sidecar = dict(scope="past_only_from_scratch", init="none", backbone="gru_phoneme_ctc",
                   pretrain_max_day=33, manifest=dict(past=list(range(34)),
                   val_index_sha256=meta["val_index_sha256"]))
    arrays = dict(trial_ids=np.arange(10), days=np.array(days), n_bins=np.diff(offsets),
                  word_intervals_valid=np.array([False] * 9 + [True]),
                  word_intervals_ms=np.array([[1800, 2000]]), word_intervals_offsets=np.array([0] * 10 + [1]))
    if change == "scope":
        sidecar["scope"] = "all_days"
    elif change == "index":
        sidecar["manifest"]["val_index_sha256"] = "0" * 64
    elif change == "trial":
        arrays["trial_ids"][9] = 0
    elif change == "duration":
        arrays["n_bins"][9] -= 1
    elif change == "offset":
        arrays["word_intervals_offsets"][3] = 1
    elif change == "validity":
        arrays["word_intervals_valid"] = np.array([])
    elif change == "days":
        arrays["days"][9] = 2
    np.savez(args.alignments, **{"val/" + key: value for key, value in arrays.items()})
    sidecar["npz_sha256"] = "0" * 64 if change == "checksum" else demo.sha(args.alignments)
    args.alignments.with_suffix(".json").write_text(json.dumps(sidecar))
    if change is not None:
        with pytest.raises(ValueError, match="alignment"):
            demo.export(args)
        assert not args.out.exists()
        return
    pack = demo.export(args)
    assert pack["alignment_sha256"] == sidecar["npz_sha256"]
    assert pack["clips"][1]["segments"] == [demo.segment(9, 4, 0, 80)]
    assert (args.out / demo.BINARY).read_bytes() == features.tobytes() + features[:80].tobytes()


@pytest.mark.parametrize("cache", [False, True])
def test_offsets_cue_times_and_guarded_same_day_donor(sample, cache):
    args, features, _, _ = sample
    if cache:
        make_cache(sample)
        (args.resources / "Spikes/trial_9.bin").unlink()
    index = demo.export(args)
    assert json.loads((args.out / demo.MANIFEST).read_text()) == index
    x = (args.out / demo.BINARY).read_bytes()
    assert index["split"] == "val" and index["dtype"] == "<f2"
    assert index["sha256"] == hashlib.sha256(x).hexdigest()
    speech, pause = index["clips"]
    assert speech["date"] == ("2023.08.13" if cache else None)
    assert speech["words"] == [demo.word("two", 110, 125), demo.word("words", 145, 175)]
    assert pause["day"] == speech["day"] and pause["offset_bins"] == 300 and pause["bins"] == 100
    assert pause["words"] == [] and pause["segments"][0]["trial"] == 9
    assert x == features.tobytes() + features[:100].tobytes()
    assert demo.export(args) == index


@pytest.mark.parametrize("bad", ["nan", "padding", "short", "size", "missing_mat", "intervals"])
def test_invalid_data_cannot_overwrite_pack(sample, bad, monkeypatch):
    args, x, meta, _ = sample
    demo.export(args)
    if bad == "nan":
        x[0, 0] = np.nan
    if bad == "padding":
        x[0, :] = -100
    if bad == "short":
        x = x[:-1]
    if bad == "size":
        monkeypatch.setattr(demo, "LIMIT", 100)
    if bad == "missing_mat":
        args.attempted_mat = Path("nonexistent")
    if bad == "intervals":
        meta["trials"][0]["word_intervals_ms"] = [[10, 50], [30, 6001]]
        (args.resources / "iphone_benchmark_bundle.json").write_text(json.dumps(meta))
    x.tofile(args.resources / "Spikes/trial_9.bin")
    before = [(args.out / k).read_bytes() for k in (demo.BINARY, demo.MANIFEST)]
    with pytest.raises(ValueError):
        demo.export(args)
    assert [(args.out / k).read_bytes() for k in (demo.BINARY, demo.MANIFEST)] == before


def test_partner_spans_use_only_past_attempted_statistics(sample, monkeypatch):
    args, _, _, _ = sample
    k = demo.kunz
    args.listening_mat = args.data_root / "listening.mat"
    args.attempted_mat = args.data_root / "attempted.mat"
    for path in (args.listening_mat, args.attempted_mat):
        path.touch()

    def block(number, behavior, shift):
        signal = np.random.default_rng(number).normal(size=(300, 512)) + shift
        trials = [k.Trial(number, i * 100, i * 100 + 50, i * 100 + 75, cue)
                  for i, cue in enumerate(("kite", "day", ""))]
        return k.Block(number, behavior, signal, trials)

    mats = {"attempted": {12: block(12, "attempted", 3), 19: block(19, "attempted", -2)},
            "listening": {6: block(6, "listening", 4), 15: block(15, "listening", 1)}}
    monkeypatch.setattr(k, "load_blocks", lambda path, name: mats[name])
    meta = demo.export(args)
    expected = k.normalized_blocks(mats["listening"], mats["attempted"], "past_block12")[15][0]
    x = np.fromfile(args.out / demo.BINARY, "<f2").reshape(-1, 512)
    clips = {c["id"]: c for c in meta["clips"]}
    heard = clips["heard-0-1"]
    assert heard["words"] == [demo.word("kite", 0, 50), demo.word("day", 100, 150)]
    assert heard["date"] == demo.DATE and heard["normalization"] == "past_block12"
    assert meta["isolated"]["stats_blocks"] == [12]
    assert all(seg["block"] in (15, 19) and seg["trial"] < 2
               for c in clips.values() if c["day"] == -1 for seg in c["segments"])
    np.testing.assert_array_equal(x[heard["offset_bins"]:][:200], expected[:200].astype("<f2"))
    rest = clips["pause-isolated"]
    np.testing.assert_array_equal(x[rest["offset_bins"]:], np.vstack((expected[75:100], expected[175:200])).astype("<f2"))
    mats["attempted"][19].raw += 100
    mats["listening"][6].raw *= 10
    demo.export(args)
    updated = np.fromfile(args.out / demo.BINARY, "<f2").reshape(-1, 512)
    np.testing.assert_array_equal(updated[heard["offset_bins"]:][:200], expected[:200].astype("<f2"))
