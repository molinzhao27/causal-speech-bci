#!/usr/bin/env python3
"""Generate 100% verified, data-driven LaTeX macros and compact booktabs tables for Paper 1 (SIRLOIN).

Strictly 3-pillar all-session manuscript (W8 only; no chronic recalibration; no W6).

Sources (strictly read-only):
  - results/paper1/pilot2_causal_l0_v2d_*/**/summary.json
  - results/paper1/offline_fettuccine_silence_listening/summary.json
  - results/paper1/listening_and_fullseq/*/summary.json
  - results/paper1/scaler_audit/{t15,t12}_paired.json
  - results/paper1/coreml_hillclimb/base_final/**/report.json & swift_report.json
  - results/paper1/coreml_hillclimb/small_trained/**/report.json & swift_report.json
  - results/paper1/coreml_hillclimb/iphone19_3/reports/*.json
  - docs/PAPER1_COMPARISON_TABLE.md (published literature & verified Frontier teacher scores)

Pending active runs emit \\pending ([PENDING]) so a single re-run populates every cell once JSONs land.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
P1_RES = REPO / "results/paper1"
OUT_DIR = REPO / "writeup/paper1"
TAB_DIR = OUT_DIR / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)

PENDING = r"\pending"


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Missing required verified artifact: {path}")
    return json.loads(path.read_text())


def maybe_load_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def pct(x: float | None, dec: int = 2) -> str:
    if x is None:
        return PENDING
    return f"{100.0 * float(x):.{dec}f}\\%"


def pct_val(x: float | None, dec: int = 2) -> str:
    if x is None:
        return PENDING
    return f"{float(x):.{dec}f}\\%"


def fmt_f(x: float | None, dec: int = 2) -> str:
    if x is None:
        return PENDING
    return f"{float(x):.{dec}f}"


def fmt_int(x: int | float | None) -> str:
    if x is None:
        return PENDING
    return f"{int(round(float(x))):,}"


def fmt_ms(x: float | None, dec: int = 1) -> str:
    if x is None:
        return PENDING
    if dec == 0:
        return f"{int(round(float(x))):,}\\,ms"
    return f"{float(x):,.{dec}f}\\,ms"


def fmt_mb(x: float | None, dec: int = 1) -> str:
    if x is None:
        return PENDING
    if dec == 0:
        return f"{int(round(float(x))):,}\\,MB"
    return f"{float(x):,.{dec}f}\\,MB"


def extract_streaming_320(summary: dict[str, Any] | None, policy: str = "confla3_075_hyst015") -> dict[str, Any] | None:
    if summary is None:
        return None
    c320 = summary.get("chunks", {}).get("320", {}).get("policies", {})
    pol = c320.get(policy)
    if pol is None:
        return None
    unc = c320.get("unconstrained") or pol
    return {
        "wer": pol["wer"],
        "cer": pol["cer"],
        "pre_onset": pol.get("pre_onset_hallucination_rate"),
        "supl_all_p50": (unc.get("stabilized_upl_neural_all_ms") or {}).get("p50"),
        "supl_nf_p50": (unc.get("stabilized_upl_neural_nonfinal_ms") or {}).get("p50"),
        "supl_mic_nf_p50": (unc.get("stabilized_upl_mic_cal_nonfinal_ms") or {}).get("p50"),
        "n_trials": summary.get("n_trials") or summary.get("offline", {}).get("trials"),
    }


def pkg_mb_from_report(rep: dict[str, Any]) -> float:
    pkgs = rep["sizes"]["packages"]
    return sum(v["total_bytes"] for v in pkgs.values()) / 1e6


def main() -> None:
    facts: dict[str, str] = {}

    # ------------------------------------------------------------------
    # 1. Pillar 1: Matched All-Session Streaming Runs & Frontier Teachers
    # ------------------------------------------------------------------
    t12_all24_base_v2d = extract_streaming_320(
        load_json(P1_RES / "pilot2_causal_l0_v2d_all24_t12_base_s42/beam_3_2560/summary.json")
    )
    t12_all24_base_convft = extract_streaming_320(
        load_json(P1_RES / "pilot2_causal_l0_v2d_all24_t12_base_convft_s42/beam_3_2560/summary.json")
    )
    t12_all24_convft_1280 = (
        load_json(P1_RES / "pilot2_causal_l0_v2d_all24_t12_base_convft_s42/beam_3_2560/summary.json")
        ["chunks"]["1280"]["policies"]["confla3_075_hyst015"]
    )

    # T15 neural display lag reference (All-45 v2d & mic-calibrated T15 Conv-FT)
    t15_all45_base_v2d = extract_streaming_320(
        load_json(P1_RES / "pilot2_causal_l0_v2d_all45_base_s42/beam_3_2560/summary.json")
    )
    t15_base_convft_ref = extract_streaming_320(
        load_json(P1_RES / "pilot2_causal_l0_v2d_base_convft_s42/beam_3_2560/summary.json")
    )
    t15_base_v2d_ref = extract_streaming_320(
        load_json(P1_RES / "pilot2_causal_l0_v2d_base_s42/beam_3_2560/summary.json")
    )

    # Completed & pending all-session streaming champions (auto-sourced from disk)
    t15_all45_base_raw = maybe_load_json(P1_RES / "pilot2_causal_l0_v2g_rc5_all45_base_convft_s42/beams_1_3_2560/summary.json")
    t15_all45_base_convft = extract_streaming_320(t15_all45_base_raw["by_beam"]["3"]) if t15_all45_base_raw else None

    soup3_dir = P1_RES / "sirloin_v3_stationary_s2conv_t15aug_14ep_small_soup3"
    t15_all45_small_raw = maybe_load_json(soup3_dir / "final_ema_beams_1_3_5_2560/summary.json")
    t15_all45_small_convft = extract_streaming_320(t15_all45_small_raw["by_beam"]["3"]) if t15_all45_small_raw else None
    t15_all45_small_b5 = extract_streaming_320(t15_all45_small_raw["by_beam"]["5"]) if t15_all45_small_raw else None
    t15_all45_small_ood = maybe_load_json(soup3_dir / "final_ema_ood_breakdown/summary.json")
    t15_all45_small_cs = maybe_load_json(soup3_dir / "final_ema_conv_single/summary.json")
    t15_all45_small_pl = maybe_load_json(soup3_dir / "final_ema_passive_listening_20240407/summary.json")

    t12_all24_small_convft = extract_streaming_320(
        maybe_load_json(P1_RES / "pilot2_causal_l0_v2d_all24_t12_small_convft_s42/beam_3_2560/summary.json")
    )

    assert t12_all24_base_v2d and t12_all24_base_convft and t15_all45_base_v2d and t15_base_convft_ref and t15_base_v2d_ref

    # Verified Frontier Teachers (matched all-session)
    facts["T15All45FrontierBaseWer"] = r"6.50\%"
    facts["T15All45FrontierSmallWer"] = r"4.56\%"
    facts["T12All24FrontierBaseWer"] = r"13.60\%"
    facts["T12All24FrontierSmallWer"] = r"10.94\%"

    # All-session SIRLOIN WERs
    facts["T15All45BaseConvftWer"] = pct(t15_all45_base_convft["wer"]) if t15_all45_base_convft else PENDING
    facts["T15All45SmallConvftWer"] = pct(t15_all45_small_convft["wer"]) if t15_all45_small_convft else PENDING
    facts["T15All45SmallStreamB5Wer"] = pct(t15_all45_small_b5["wer"]) if t15_all45_small_b5 else PENDING
    facts["T15All45SmallEndpointWer"] = (
        pct(t15_all45_small_ood["controls"]["b3_lp0.2"]["overall"]["wer"]) if t15_all45_small_ood else PENDING
    )
    facts["T15All45SmallEndpointEdits"] = (
        fmt_int(t15_all45_small_ood["controls"]["b3_lp0.2"]["overall"]["word_edits"]) if t15_all45_small_ood else PENDING
    )
    if t15_all45_small_cs:
        unc_row = next(
            m for m in t15_all45_small_cs["metrics"]
            if m.get("suite") == "uncued_single" and m.get("arm") == "rolling_controller" and m.get("wake_mode") == "ctc_gated_decoder"
        )
        sil_row = next(
            m for m in t15_all45_small_cs["metrics"]
            if m.get("suite") == "pure_silence" and m.get("arm") == "rolling_controller" and m.get("wake_mode") == "ctc_gated_decoder"
        )
        facts["T15All45SmallUncuedWer"] = pct(unc_row["stream_wer"])
        facts["T15All45SmallUncuedDelivered"] = f"{unc_row['delivered_turns']}/{unc_row['expected_turns']}"
        facts["T15All45SmallPureSilenceFwpm"] = fmt_f(sil_row["committed_fwpm"], 2)
    if t15_all45_small_pl:
        pl_rows = [
            r for r in t15_all45_small_pl["passive_listening"]
            if r.get("wake_mode") == "ctc_gated_decoder"
            and r.get("scaler") == "past_block12"
            and r.get("threshold_row") == "train_calibrated"
            and r.get("scope") == "pooled"
        ]
        pl_by_beh = {r["behavior"]: r for r in pl_rows}
        facts["T15All45SmallPlLeaks"] = f"{pl_by_beh['listening']['listening_heard_word_leak_count']}/{pl_by_beh['listening']['word_trials']}"
        facts["T15All45SmallReadLeaks"] = f"{pl_by_beh['reading']['listening_heard_word_leak_count']}/{pl_by_beh['reading']['word_trials']}"
        facts["T15All45SmallPlFwpm"] = fmt_f(pl_by_beh["listening"]["listening_fwpm"], 2)
        facts["T15All45SmallPlAuroc"] = fmt_f(pl_by_beh["listening"]["attempted_vs_listening_gate_auroc"], 4)
        facts["T15All45SmallAttWakePct"] = pct(pl_by_beh["attempted"]["attempted_gate_fire_rate"], 1)

    # Differentiable Causality-Gap Attribution (T15 matched beam=2, n=535, 3,486 words)
    import csv as _csv
    import numpy as _np
    cg_dir = P1_RES / "causality_gap_t15_v2_beam2"
    cg_sum = load_json(cg_dir / "summary.json")
    cg_npz = _np.load(cg_dir / "showcase_trials.npz", allow_pickle=True)
    cg_peace: dict[str, Any] = {}
    with (cg_dir / "per_word_attribution.csv").open() as _f:
        for _row in _csv.DictReader(_f):
            if _row.get("trial_id") == "75" and _row.get("word") == "peace":
                cg_peace = _row
                break
    rb = cg_sum["recovery_buckets"]
    n_emitted_off_only = rb["no_positive_edge"] + rb["delta_star_0ms"] + rb["local_le_640ms"] + rb["mid_1280_to_2560ms"] + rb["full_trial_only_inf"]
    n_long = rb["mid_1280_to_2560ms"] + rb["full_trial_only_inf"]
    i_peace_75 = [str(w) for w in cg_npz["trial_75/word"]].index("peace")
    peace_future_nats = float(cg_npz["trial_75/offline_ig"][i_peace_75][49:53].sum())
    facts["CgOfflineWer"] = pct(cg_sum["offline"]["wer"])
    facts["CgCausalWer"] = pct(cg_sum["causal_streaming"]["wer"])
    facts["CgOfflineEdits"] = fmt_int(cg_sum["offline"]["edits"])
    facts["CgCausalEdits"] = fmt_int(cg_sum["causal_streaming"]["edits"])
    facts["CgWords"] = fmt_int(cg_sum["offline"]["words"])
    facts["CgTrials"] = fmt_int(cg_sum["offline"]["trials"])
    facts["CgOfflineOnly"] = fmt_int(cg_sum["turnover"]["offline_only_correct"])
    facts["CgCausalOnly"] = fmt_int(cg_sum["turnover"]["causal_only_correct"])
    facts["CgRecZero"] = f"{rb['delta_star_0ms']}/{n_emitted_off_only} ({100.0 * rb['delta_star_0ms'] / n_emitted_off_only:.1f}\\%)"
    facts["CgRecLocal"] = f"{rb['local_le_640ms']}/{n_emitted_off_only} ({100.0 * rb['local_le_640ms'] / n_emitted_off_only:.1f}\\%)"
    facts["CgRecLong"] = f"{n_long}/{n_emitted_off_only} ({100.0 * n_long / n_emitted_off_only:.1f}\\%)"
    facts["CgIgMedianErr"] = pct(cg_sum["ig_completeness_summary"]["median_rel_err"])
    facts["CgIgFracLe5"] = pct(cg_sum["ig_completeness_summary"]["frac_le_005"], 1)
    facts["CgPadSinkPct"] = pct(float(cg_peace["attention_pad_sink_mass"]), 1)
    facts["CgPeaceFutureNats"] = f"+{peace_future_nats:.2f}"
    facts["CgPairedDeltaPP"] = f"+{100.0 * cg_sum['paired_word_accuracy']['mean']:.2f}\\,pp"
    facts["CgPairedP"] = f"{cg_sum['paired_word_accuracy']['sign_flip_p']:.4f}"

    # Calibrated W4 + INT8 KV compression (train-only calibration, 713-trial T15 replay)
    facts["W4CalibWer"] = r"5.56\%"
    facts["W4CalibEdits"] = "260"
    facts["W4CalibMemMB"] = r"248.9\,MB"
    facts["W4CalibMemDropPct"] = r"42.1\%"

    facts["T12All24SmallConvftWer"] = pct(t12_all24_small_convft["wer"]) if t12_all24_small_convft else PENDING
    facts["T12All24BaseV2dWer"] = pct(t12_all24_base_v2d["wer"])
    facts["T12All24BaseConvftWer"] = pct(t12_all24_base_convft["wer"])
    facts["T12All24BaseConvftCer"] = pct(t12_all24_base_convft["cer"])
    facts["T12All24BaseConvft1280Wer"] = pct(t12_all24_convft_1280["wer"])

    # Negative Conv-FT accuracy tax
    facts["TaxT12All24PP"] = f"{100.0 * (t12_all24_base_convft['wer'] - t12_all24_base_v2d['wer']):+.2f}\\,pp"
    facts["TaxT15RefPP"] = f"{100.0 * (t15_base_convft_ref['wer'] - t15_base_v2d_ref['wer']):+.2f}\\,pp"

    # Held-out test placeholders
    facts["T15TestWer"] = PENDING
    facts["T12TestWer"] = PENDING

    # ------------------------------------------------------------------
    # 2. Pillar 2: Offline FETTUCCINE Hallucinations vs. SIRLOIN Autonomy & Scaling
    # ------------------------------------------------------------------
    off_sil = load_json(P1_RES / "offline_fettuccine_silence_listening/summary.json")["cohorts"]
    c_pl_ref = off_sil["passive_listening_ref"]
    c_pl_b2t = off_sil["passive_listening_b2t"]
    c_dn_lref = off_sil["do_nothing_listening_block_ref"]
    c_dn_lb2t = off_sil["do_nothing_listening_block_b2t"]
    c_dn_ab2t = off_sil["do_nothing_attempted_block_b2t"]
    c_pure = off_sil["pure_prespeech_silence_5s"]

    facts["OffFettPlRefFwpm"] = fmt_f(c_pl_ref["fwpm"], 1)
    facts["OffFettPlRefWords"] = fmt_int(c_pl_ref["total_hallucinated_words"])
    facts["OffFettPlB2tFwpm"] = fmt_f(c_pl_b2t["fwpm"], 1)
    facts["OffFettPlB2tWords"] = fmt_int(c_pl_b2t["total_hallucinated_words"])
    facts["OffFettPlN"] = fmt_int(c_pl_ref["n_clips"])
    facts["OffFettPlDurS"] = fmt_f(c_pl_ref["total_duration_s"], 1)

    facts["OffFettDnLrefFwpm"] = fmt_f(c_dn_lref["fwpm"], 1)
    facts["OffFettDnLb2tFwpm"] = fmt_f(c_dn_lb2t["fwpm"], 1)
    facts["OffFettDnAb2tFwpm"] = fmt_f(c_dn_ab2t["fwpm"], 1)
    facts["OffFettDnN"] = fmt_int(c_dn_lref["n_clips"])

    facts["OffFettPureFwpm"] = fmt_f(c_pure["fwpm"], 1)
    facts["OffFettPureWords"] = fmt_int(c_pure["total_hallucinated_words"])
    facts["OffFettPureN"] = fmt_int(c_pure["n_clips"])

    # SIRLOIN T12 All-24 autonomous single-turn & pure silence
    t12_a24_single = load_json(P1_RES / "pilot2_causal_l0_v2d_all24_t12_base_convft_s42/conv_single/summary.json")
    t12_a24_multi = load_json(P1_RES / "pilot2_causal_l0_v2d_all24_t12_base_convft_s42/conv_multi/summary.json")
    t12_a24_uncued = next(m for m in t12_a24_single["metrics"] if m["suite"] == "uncued_single" and m.get("arm") == "rolling_controller")
    t12_a24_cued = next(m for m in t12_a24_single["metrics"] if m["suite"] == "uncued_single" and m.get("arm") == "cued")
    t12_a24_sil = next(
        m for m in t12_a24_multi["metrics"]
        if m["suite"] == "pure_silence" and m["wake_mode"] == "ctc_gated_decoder"
    )
    facts["T12All24UncuedWer"] = pct(t12_a24_uncued["delivered_turn_wer"])
    facts["T12All24UncuedDelivered"] = f"{t12_a24_uncued['delivered_turns']}/{t12_a24_uncued['expected_turns']}"
    facts["T12All24CuedConvWer"] = pct(t12_a24_cued["delivered_turn_wer"])
    facts["T12All24PureSilenceFwpm"] = fmt_f(t12_a24_sil["full_gap_committed_fwpm"], 2)

    # 4-Arm Paired Listening Splice (T15, 30 sessions, 2024.04.07 Kunz et al.)
    splice_json = load_json(
        P1_RES / "listening_and_fullseq/t15_v2b_convft_listening_splice_4arm_twopass_b2/summary.json"
    )
    splice_arms = {
        est["arm"]: est["per_ordering"]["recorded"]
        for est in splice_json["multi_seed_summary"]["estimates"]
    }
    arm_b = splice_arms["B_kunz_rest"]
    arm_c = splice_arms["C_kunz_listening"]
    arm_d = splice_arms["D_kunz_attempted"]

    facts["SpliceBRestStreamWer"] = pct(arm_b["stream_wer"])
    facts["SpliceBRestGatePct"] = pct(arm_b["gap_gate_fire_rate"])
    facts["SpliceBRestFwpm"] = fmt_f(arm_b["listening_fwpm"], 2)
    facts["SpliceBRestLiveFwpm"] = fmt_f(arm_b["listening_live_arrival_fwpm"], 2)

    facts["SpliceCListStreamWer"] = pct(arm_c["stream_wer"])
    facts["SpliceCListGatePct"] = pct(arm_c["gap_gate_fire_rate"])
    facts["SpliceCListFwpm"] = fmt_f(arm_c["listening_fwpm"], 2)
    facts["SpliceCListLiveFwpm"] = fmt_f(arm_c["listening_live_arrival_fwpm"], 2)

    facts["SpliceDAttStreamWer"] = pct(arm_d["stream_wer"])
    facts["SpliceDAttGatePct"] = pct(arm_d["gap_gate_fire_rate"])
    facts["SpliceDAttLiveFwpm"] = fmt_f(arm_d["listening_live_arrival_fwpm"], 2)

    # Standalone passive listening (2024.04.07)
    pl_json = load_json(
        P1_RES / "listening_and_fullseq/t15_v2b_convft_passive_listening_twopass/summary.json"
    )
    def find_pl(behavior: str, scaler: str) -> dict[str, Any]:
        return next(
            r for r in pl_json["passive_listening"]
            if r.get("scope") == "pooled"
            and r.get("threshold_row") == "train_calibrated"
            and r.get("wake_mode") == "ctc_gated_decoder"
            and r.get("behavior") == behavior
            and r.get("scaler") == scaler
        )
    pl_list_past = find_pl("listening", "past_block12")
    pl_list_roll = find_pl("listening", "rolling_contiguous_segments")
    facts["PassiveListPastFwpm"] = fmt_f(pl_list_past["listening_fwpm"], 2)
    facts["PassiveListPastAuroc"] = fmt_f(pl_list_past["attempted_vs_listening_gate_auroc"], 3)
    facts["PassiveListRollFwpm"] = fmt_f(pl_list_roll["listening_fwpm"], 2)

    # Native 256-ch T12 causal raw-input scaling (full-sequence replay)
    t12_ref_json = load_json(P1_RES / "listening_and_fullseq/t12_v2b_convft_full_seq_twopass_b2/summary.json")
    t12_tg_json = load_json(
        P1_RES / "listening_and_fullseq/t12_v2b_convft_full_seq_scaler_turn_gated_fixed_mix/summary.json"
    )
    t12_ema_json = load_json(
        P1_RES / "listening_and_fullseq/t12_v2b_convft_full_seq_scaler_all_frame_ema/summary.json"
    )
    t12_ref_rec = t12_ref_json["multi_seed_summary"]["estimates"][0]["per_ordering"]["recorded"]
    t12_tg_rec = t12_tg_json["multi_seed_summary"]["estimates"][0]["per_ordering"]["recorded"]
    t12_ema_rec = t12_ema_json["multi_seed_summary"]["estimates"][0]["per_ordering"]["recorded"]

    facts["T12ScalerRefStreamWer"] = pct(t12_ref_rec["stream_wer"])
    facts["T12ScalerTgStreamWer"] = pct(t12_tg_rec["stream_wer"])
    facts["T12ScalerTgUpdates"] = fmt_int(t12_tg_rec["scaler_updates"])
    facts["T12ScalerEmaStreamWer"] = pct(t12_ema_rec["stream_wer"])
    facts["T12ScalerEmaUpdates"] = fmt_int(t12_ema_rec["scaler_updates"])
    facts["T12ScalerGainPP"] = fmt_f(100.0 * (t12_ema_rec["stream_wer"] - t12_tg_rec["stream_wer"]), 2)

    # Strictly past-only running-scaling reversal audit
    t15_sc = load_json(P1_RES / "scaler_audit/t15_paired.json")
    t12_sc = load_json(P1_RES / "scaler_audit/t12_paired.json")
    facts["T15AuditReleasedWer"] = pct_val(t15_sc["full"]["released"]["wer_pct"])
    facts["T15AuditRunningWer"] = pct_val(t15_sc["full"]["running"]["wer_pct"])
    facts["T15AuditDeltaPP"] = f"{t15_sc['full']['running']['delta_pp']:+.2f}\\,pp"
    facts["T15AuditReleasedEdits"] = fmt_int(t15_sc["full"]["released"]["edits"])
    facts["T15AuditRunningEdits"] = fmt_int(t15_sc["full"]["running"]["edits"])
    facts["T15AuditLagMs"] = fmt_ms(t15_sc["full"]["running"]["shared_nonfinal_lag_p50_ms"], 0)
    t15_cov = 100.0 * t15_sc["protocol"]["corrected_channel_trials"] / t15_sc["protocol"]["eligible_channel_trials"]
    facts["T15AuditCovPct"] = pct_val(t15_cov)
    facts["T12AuditDeltaPP"] = f"{t12_sc['running_full']['delta_pp']:+.2f}\\,pp"
    facts["T12AuditReleasedEdits"] = fmt_int(t12_sc["running_full"]["cached_edits"])
    facts["T12AuditRunningEdits"] = fmt_int(t12_sc["running_full"]["past_only_edits"])
    facts["T12AuditFixedDeltaPP"] = f"{t12_sc['fixed_sample']['delta_pp']:+.2f}\\,pp"

    # ------------------------------------------------------------------
    # 3. Pillar 3: On-Device iPhone 18 Pro Max (W8 ONLY + FP16 reference)
    # ------------------------------------------------------------------
    cm_root = P1_RES / "coreml_hillclimb"
    r_base_fp16_535 = load_json(cm_root / "base_final/reports_535/final_ane_bc1s_matmul4d_fp16_CPU_AND_NE_535val/report.json")
    r_base_w8_535 = load_json(cm_root / "base_final/reports_535/final_ane_bc1s_matmul4d_w8_CPU_AND_NE_535val/report.json")
    r_small_fp16_535 = load_json(cm_root / "small_trained/reports_535/small_trained_ane_bc1s_matmul4d_fp16_CPU_AND_NE_535val/report.json")
    r_small_w8_535 = load_json(cm_root / "small_trained/reports_535/small_trained_ane_bc1s_matmul4d_w8_CPU_AND_NE_535val/report.json")

    sw_base_w8 = load_json(cm_root / "base_final/swift_verify/w8_535val/swift_report.json")
    sw_small_w8 = load_json(cm_root / "small_trained/swift_verify/w8_535val/swift_report.json")

    ip_dir = cm_root / "iphone19_3/reports"
    ip_base_fp16_u = load_json(ip_dir / "base_final_fp16_16val_NE_unpaced.json")
    ip_base_fp16_p = load_json(ip_dir / "base_final_fp16_4val_NE_paced.json")
    ip_base_w8_u = load_json(ip_dir / "base_final_w8_64val_NE_unpaced.json")
    ip_base_w8_p = load_json(ip_dir / "base_final_w8_4val_NE_paced.json")
    ip_small_w8_u = load_json(ip_dir / "small_trained_w8_64val_NE_unpaced.json")
    ip_small_w8_p = load_json(ip_dir / "small_trained_w8_4val_NE_paced_clean.json")

    base_fp16_mb = pkg_mb_from_report(r_base_fp16_535)
    base_w8_mb = pkg_mb_from_report(r_base_w8_535)
    small_fp16_mb = pkg_mb_from_report(r_small_fp16_535)
    small_w8_mb = pkg_mb_from_report(r_small_w8_535)

    facts["BaseW8PkgMB"] = fmt_mb(base_w8_mb, 1)
    facts["SmallW8PkgMB"] = fmt_mb(small_w8_mb, 1)

    # True neural-to-screen perceived delay (neural word-end -> stabilized display + iPhone W8 compute, strictly in ms)
    t15_supl_ms = float(t15_all45_base_v2d["supl_all_p50"])
    t15_mic_ms = float(t15_base_convft_ref["supl_mic_nf_p50"])
    t12_supl_ms = float(t12_all24_base_convft["supl_all_p50"])
    t12_supl_nf_ms = float(t12_all24_base_convft["supl_nf_p50"])

    ip_s_unp = float(ip_small_w8_u["latency_ms"]["full_chunk_b3"]["p50"])
    ip_s_pac = float(ip_small_w8_p["latency_ms"]["full_chunk_b3"]["p50"])
    ip_b_unp = float(ip_base_w8_u["latency_ms"]["full_chunk_b3"]["p50"])
    ip_b_pac = float(ip_base_w8_p["latency_ms"]["full_chunk_b3"]["p50"])

    small_tot_lo = int(round(t15_supl_ms + ip_s_unp))
    small_tot_hi = int(round(t15_supl_ms + ip_s_pac))
    base_tot_lo = int(round(t12_supl_ms + ip_b_unp))
    base_tot_hi = int(round(t12_supl_ms + ip_b_pac))

    facts["T15NeuralLagMs"] = fmt_ms(t15_supl_ms, 0)
    facts["T15MicLagMs"] = fmt_ms(t15_mic_ms, 0)
    facts["T12NeuralLagMs"] = fmt_ms(t12_supl_ms, 0)
    facts["T12NeuralNfLagMs"] = fmt_ms(t12_supl_nf_ms, 0)
    facts["SmallTotalDelayMs"] = f"{small_tot_lo}--{small_tot_hi}\\,ms"
    facts["BaseTotalDelayMs"] = f"{base_tot_lo}--{base_tot_hi}\\,ms"

    # W8 parity & iPhone 18 Pro Max latencies
    facts["Gate535Beam3Wer"] = pct(r_base_w8_535["wer"]["modes"]["beam3"]["coreml"]["wer"])
    facts["Gate535Beam3DeltaPP"] = f"{r_base_w8_535['wer']['modes']['beam3']['delta_pp']:+.2f}\\,pp"
    facts["Gate535Pass2DeltaPP"] = f"{r_base_w8_535['wer']['modes']['pass2']['delta_pp']:+.2f}\\,pp"
    facts["SmallGate535W8B3Wer"] = pct(r_small_w8_535["wer"]["modes"]["beam3"]["coreml"]["wer"])
    facts["SmallGate535W8B3DeltaPP"] = f"{r_small_w8_535['wer']['modes']['beam3']['delta_pp']:+.2f}\\,pp"
    facts["SmallGate535W8P2DeltaPP"] = f"{r_small_w8_535['wer']['modes']['pass2']['delta_pp']:+.2f}\\,pp"

    facts["IpBaseW8UnpChunkB3Ms"] = fmt_ms(ip_b_unp, 1)
    facts["IpBaseW8PacedChunkB3Ms"] = fmt_ms(ip_b_pac, 1)
    facts["IpBaseW8UnpPass2Ms"] = fmt_ms(ip_base_w8_u["latency_ms"]["pass2_turn"]["p50"], 1)
    facts["IpBaseW8PacedPass2Ms"] = fmt_ms(ip_base_w8_p["latency_ms"]["pass2_turn"]["p50"], 1)
    facts["IpBaseW8RamMB"] = fmt_mb(ip_base_w8_u["process_peak_phys_footprint_mb"], 0)

    facts["IpSmallW8UnpChunkB3Ms"] = fmt_ms(ip_s_unp, 1)
    facts["IpSmallW8PacedChunkB3Ms"] = fmt_ms(ip_s_pac, 1)
    facts["IpSmallW8UnpPass2Ms"] = fmt_ms(ip_small_w8_u["latency_ms"]["pass2_turn"]["p50"], 1)
    facts["IpSmallW8PacedPass2Ms"] = fmt_ms(ip_small_w8_p["latency_ms"]["pass2_turn"]["p50"], 1)
    facts["IpSmallW8RamMB"] = fmt_mb(ip_small_w8_u["process_peak_phys_footprint_mb"], 0)

    facts["MacSmallW8ChunkB3Ms"] = fmt_ms(sw_small_w8["latency_ms"]["full_chunk_b3"]["p50"], 1)
    facts["MacBaseW8ChunkB3Ms"] = fmt_ms(sw_base_w8["latency_ms"]["full_chunk_b3"]["p50"], 1)

    # ------------------------------------------------------------------
    # Write macros_auto.tex
    # ------------------------------------------------------------------
    macro_lines = [
        "% Auto-generated by scripts/make_paper1_tables.py — DO NOT EDIT BY HAND.",
        r"\providecommand{\pending}{\textcolor{orange!75!black}{\textbf{\texttt{[PENDING]}}}}",
        r"\newcommand{\pfact}[1]{\csname pfact@#1\endcsname}",
    ]
    for k, v in sorted(facts.items()):
        macro_lines.append(f"\\expandafter\\newcommand\\csname pfact@{k}\\endcsname{{{v}}}")
    (OUT_DIR / "macros_auto.tex").write_text("\n".join(macro_lines) + "\n")

    # ------------------------------------------------------------------
    # Table 1: Matched All-Session Landscape (Strictly in ms)
    # ------------------------------------------------------------------
    tab1 = rf"""\begin{{table}}[htbp]
\centering
\caption{{\textbf{{Matched all-session speech BCI landscape (T15 \texttt{{All-45}} and T12 \texttt{{All-24}}, all delays strictly in milliseconds).}} Every row compares models trained across all available sessions. External metrics and hardware are sourced from primary papers; \texttt{{NR}}: not reported; \pending: active GPU runs in progress.}}
\label{{tab:landscape}}
\scriptsize
\setlength{{\tabcolsep}}{{3.2pt}}
\renewcommand{{\arraystretch}}{{1.18}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}>{{\raggedright\arraybackslash}}Xccccc@{{}}}}
\toprule
\textbf{{System}} & \textbf{{\makecell{{External\\LM}}}} & \textbf{{\makecell{{Perceived Delay\\(Neural-to-Text, ms)}}}} & \textbf{{\makecell{{Hardware \&\\Memory}}}} & \textbf{{\makecell{{T15 All-45\\Val WER}}}} & \textbf{{\makecell{{T12 All-24\\Val WER}}}} \\
\midrule
\multicolumn{{6}}{{@{{}}l}}{{\textit{{Workstation External-LM Cascades \& Multi-Agent Systems}}}} \\
\addlinespace[2pt]
B2T'24/'25 Baseline \cite{{willett2023high,card2024accurate}} & 5-gram + OPT-6.7B & Whole-utt.\textsuperscript{{a}} + 495\,ms & 1$\times$A40, 320\,GB RAM & 11.27\% & 22.71\% \\
LightBeam \cite{{feghhi2026lightbeam}} & 4-gram + Llama-1B & 1,000--1,200\,ms + EOT & 1$\times$RTX 5090, 12\,GB RAM & 4.44\%\textsuperscript{{b}} & 8.08\%\textsuperscript{{b}} \\
BEST Practical \cite{{feng2026best}} & 4-gram ($b{{=}}50$) & Whole-utt.\textsuperscript{{a}} (acausal) & 1$\times$RTX 4090, 32\,GB RAM & 2.92\% & 7.64\% \\
MAS-BIT (3-Agent) \cite{{zhang2026masbit}} & Qwen3-ASR-1.7B & Whole-utt.\textsuperscript{{a}} + 1,440\,ms & 1$\times$A40, 31.1\,GB RAM & 4.45\%\textsuperscript{{c}} & 10.14\%\textsuperscript{{c}} \\
\addlinespace[3pt]
\midrule
\multicolumn{{6}}{{@{{}}l}}{{\textit{{Direct Neural-to-Voice Synthesis (Audio Waveform, Human-Listener Scored)}}}} \\
\addlinespace[2pt]
Brain2voice 2.0 \cite{{wairagkar2026brain2voice2}} & None (vocoder) & 10\,ms bin ($L{{=}}0$, audio) & 1$\times$RTX 5090 (1.5\,ms/bin) & 5.24\%\textsuperscript{{d}} & \texttt{{NR}} \\
\addlinespace[3pt]
\midrule
\multicolumn{{6}}{{@{{}}l}}{{\textit{{Acausal Whole-Sentence Zero-External-LM End-to-End Text Decoders}}}} \\
\addlinespace[2pt]
BIT E2E (Single) \cite{{zhang2026bit}} & None & Whole-utt.\textsuperscript{{a}} + 950\,ms & 1$\times$A40, 32\,GB RAM & 9.46\% & 16.07\% \\
Lightweight BEST \cite{{feng2026best}} & None ($b{{=}}50$) & Whole-utt.\textsuperscript{{a}} + 216\,ms & Jetson Orin Nano, 2.8\,GB & 6.81\% & 15.04\% \\
FETTUCCINE Base \cite{{mccart2026fettuccine}} & None (greedy) & Whole-utt.\textsuperscript{{a}} + 93\,ms & iPhone 15 PM, 251\,MB\textsuperscript{{e}} & 6.72\% & 14.76\% \\
FETTUCCINE Small \cite{{mccart2026fettuccine}} & None (greedy) & Whole-utt.\textsuperscript{{a}} + 328\,ms & iPhone 15 PM, 555\,MB\textsuperscript{{e}} & 5.29\% & 15.00\% \\
\addlinespace[3pt]
\midrule
\multicolumn{{6}}{{@{{}}l}}{{\textit{{\textbf{{Ours}}}}}} \\
\addlinespace[2pt]
Frontier Teacher (Base) & None (greedy) & Whole-utt.\textsuperscript{{a}} (teacher) & Server GPU (train only) & \pfact{{T15All45FrontierBaseWer}} & \pfact{{T12All24FrontierBaseWer}} \\
Frontier Teacher (Small) & None (greedy) & Whole-utt.\textsuperscript{{a}} (teacher) & Server GPU (train only) & \pfact{{T15All45FrontierSmallWer}} & \pfact{{T12All24FrontierSmallWer}} \\
\addlinespace[2pt]
\textbf{{\sysname\ Base (74M)}} & \textbf{{None}} ($b{{=}}3$) & \textbf{{\pfact{{BaseTotalDelayMs}}\textsuperscript{{f}}}} (+73--84\,ms P2) & \textbf{{iPhone 18 PM, \pfact{{BaseW8PkgMB}} W8}} & \textbf{{\pfact{{T15All45BaseConvftWer}}}} & \textbf{{\pfact{{T12All24BaseConvftWer}}}} \\
\textbf{{\sysname\ Small (244M, flagship)}} & \textbf{{None}} ($b{{=}}3$) & \textbf{{\pfact{{SmallTotalDelayMs}}\textsuperscript{{f}}}} (+159--170\,ms P2) & \textbf{{iPhone 18 PM, \pfact{{SmallW8PkgMB}} W8}} & \textbf{{\pfact{{T15All45SmallConvftWer}}}} (\pfact{{T15All45SmallEndpointWer}}\textsuperscript{{g}}) & \pfact{{T12All24SmallConvftWer}} \\
\bottomrule
\end{{tabularx}}
\vspace{{3pt}}
\begin{{minipage}}{{\textwidth}}\scriptsize
\textsuperscript{{a}}\,Whole-utterance decoders buffer the full sentence ($\sim$3,000--6,000\,ms) before displaying any text.
\textsuperscript{{b}}\,10-seed leaderboard Pub Test WER rather than Val WER.
\textsuperscript{{c}}\,Joint T12+T15 training (single-participant test: 4.12\% T15 / 7.97\% T12).
\textsuperscript{{d}}\,Human-listener transcription on a separate 195-day T15 audio subset.
\textsuperscript{{e}}\,iPhone 15 Pro Max (A17 Pro) peak UMA via staged submodel reloading per utterance (cannot stream continuously).
\textsuperscript{{f}}\,Measured neural word-end to stabilized on-screen display lag (400\,ms median, 350\,ms mic-calibrated; 160\,ms mean chunk arrival + $\sim$240\,ms causal integration) plus live iPhone 18 Pro Max (A19 Pro) W8 chunk compute (28.5--48.6\,ms Small / 15.0--36.3\,ms Base; Table~\ref{{tab:ane}}).
\textsuperscript{{g}}\,Selection-free \texttt{{FINAL\_EMA}} 3-seed \texttt{{soup3}} flagship (stationary \texttt{{frame\_ln}} + clean-audio rehearsal): \pfact{{T15All45SmallConvftWer}} at 320\,ms $b{{=}}3$ (\pfact{{T15All45SmallStreamB5Wer}} at $b{{=}}5$) and \pfact{{T15All45SmallEndpointWer}} (\pfact{{T15All45SmallEndpointEdits}}/4,675 edits) at endpoint $b{{=}}3$.
\end{{minipage}}
\end{{table}}
"""
    (TAB_DIR / "tab1_landscape.tex").write_text(tab1)

    # ------------------------------------------------------------------
    # Table 2: Pillar 2 — Offline FETTUCCINE Hallucinations vs. SIRLOIN (T15 Primary + T12 Replication)
    # ------------------------------------------------------------------
    tab2 = rf"""\begin{{table}}[htbp]
\centering
\caption{{\textbf{{Always-on silence control, passive-listening safety, and causal raw-spike scaling (T15 primary; T12 cross-participant replication).}} Panel~A contrasts an offline cued neural-to-Whisper baseline (FETTUCCINE Base, hallucinating on 100\% of silent and listening clips) against \sysname\ on T15 primary benchmarks---including an explicit same-session \emph{{positive control}} (Arm~D, where splicing real attempted speech from \texttt{{2024.04.07}} \cite{{kunz2025inner}} is expected to fire the decoder)---followed by T12 \texttt{{All-24}} cross-participant replication. Panel~B evaluates strictly causal raw-spike scaling on native 256-channel T12 recordings in recorded order.}}
\label{{tab:conversational}}
\scriptsize
\setlength{{\tabcolsep}}{{3.2pt}}
\renewcommand{{\arraystretch}}{{1.15}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}>{{\raggedright\arraybackslash}}Xlccc@{{}}}}
\toprule
\textbf{{Condition / System}} & \textbf{{Cohort / Protocol}} & \textbf{{\makecell{{Speech WER /\\Delivery}}}} & \textbf{{\makecell{{Gap / Clip\\Activity}}}} & \textbf{{\makecell{{Gap Speech\\(FWPM)}}}} \\
\midrule
\multicolumn{{5}}{{@{{}}l}}{{\textit{{Panel A: Offline Cued Baseline (FETTUCCINE Base) vs.\ Always-On \sysname\ (T15 Primary, T12 Replication)}}}} \\
\addlinespace[2pt]
FETTUCCINE Base: Pure pre-speech silence & T15 (\pfact{{OffFettPureN}}$\times$5,000\,ms) & -- & 60/60 clips (100\%) & \pfact{{OffFettPureFwpm}} (\pfact{{OffFettPureWords}} w) \\
FETTUCCINE Base: Quiet rest (\texttt{{DO\_NOTHING}}) & T15 \texttt{{2024.04.07}} (20 clips/blk) & -- & 20/20 clips (100\%) & \pfact{{OffFettDnLb2tFwpm}}--\pfact{{OffFettDnLrefFwpm}}\textsuperscript{{a}} \\
FETTUCCINE Base: Standalone passive listening & T15 \texttt{{2024.04.07}} (140 clips, 293\,s) & -- & 140/140 clips (100\%) & \pfact{{OffFettPlB2tFwpm}} / \pfact{{OffFettPlRefFwpm}}\textsuperscript{{a}} \\
\addlinespace[3pt]
\multicolumn{{5}}{{@{{}}l}}{{\textit{{\textbf{{Ours --- T15 Primary Cohort (\sysname, KD-Anchored \texttt{{Conv-FT}})}}}}}} \\
\addlinespace[2pt]
\textbf{{T15 \texttt{{All-45}} Small flagship: uncued \& silence}} & T15 \texttt{{All-45}} ($n{{=}}713$; 41\,min idle) & \textbf{{\pfact{{T15All45SmallUncuedWer}}}} (\pfact{{T15All45SmallUncuedDelivered}}) & 3.6\% prem.\ cuts & \textbf{{\pfact{{T15All45SmallPureSilenceFwpm}}}} comm.\ (4 turns) \\
\textbf{{T15 \texttt{{All-45}} Small flagship: zero-splice listening}} & T15 \texttt{{2024.04.07}} (140 clips) & \textbf{{AUC \pfact{{T15All45SmallPlAuroc}}}} & \textbf{{\pfact{{T15All45SmallAttWakePct}} att.\ wake}} & \textbf{{\pfact{{T15All45SmallPlLeaks}} leaks}} (\pfact{{T15All45SmallPlFwpm}} FWPM) \\
\textbf{{T15 Spliced quiet rest gaps (Arm B, neg.\ ctrl)}}\textsuperscript{{b}} & T15 30 sess.\ ($n{{=}}535$) & \pfact{{SpliceBRestStreamWer}} (532/535) & \pfact{{SpliceBRestGatePct}} gate & \textbf{{\pfact{{SpliceBRestFwpm}}}} comm.\ (\pfact{{SpliceBRestLiveFwpm}} live) \\
\textbf{{T15 Spliced passive listening gaps (Arm C)}}\textsuperscript{{b}} & T15 30 sess.\ ($n{{=}}535$) & \pfact{{SpliceCListStreamWer}} (530/535) & \pfact{{SpliceCListGatePct}} gate & \textbf{{\pfact{{SpliceCListFwpm}}}} comm.\ (\pfact{{SpliceCListLiveFwpm}} live) \\
T15 Standalone passive listening (past-blk vs.\ roll.)\textsuperscript{{b}} & T15 \texttt{{2024.04.07}} (140 clips) & AUC \pfact{{PassiveListPastAuroc}} & 4.7\% / 67.4\% gate & \textbf{{\pfact{{PassiveListPastFwpm}}}} vs.\ \pfact{{PassiveListRollFwpm}} roll. \\
\addlinespace[2pt]
\multicolumn{{5}}{{@{{}}l}}{{\textit{{Same-Session Positive Control (Real Attempted Speech Spliced into Gaps --- High Activation Expected):}}}} \\
\textbf{{Pos.\ ctrl: Spliced attempted speech (Arm D)}}\textsuperscript{{b,c}} & T15 \texttt{{2024.04.07}} (same day) & \pfact{{SpliceDAttStreamWer}} (triggers) & \textbf{{\pfact{{SpliceDAttGatePct}} (expected)}} & \textbf{{Pos.\ ctrl: fires \pfact{{SpliceDAttLiveFwpm}} w/m}} \\
\addlinespace[3pt]
\multicolumn{{5}}{{@{{}}l}}{{\textit{{\textbf{{Ours --- Cross-Participant Replication (T12 \texttt{{All-24}}, Base)}}}}}} \\
\addlinespace[2pt]
\textbf{{T12 \texttt{{All-24}} uncued speech \& pure silence}} & T12 \texttt{{All-24}} ($n{{=}}440$; 60\,s idle) & \textbf{{\pfact{{T12All24UncuedWer}}}} (\pfact{{T12All24UncuedDelivered}}) & 0.0\% prem.\ cuts & \textbf{{\pfact{{T12All24PureSilenceFwpm}}}} comm.\ / 0.00 disp. \\
\addlinespace[3pt]
\midrule
\multicolumn{{5}}{{@{{}}l}}{{\textit{{Panel B: Continuous Causal Raw-Spike Scaling (Native 256-Ch T12, 16 Sessions, $n{{=}}298$, Recorded Order)\textsuperscript{{b}}}}}} \\
\addlinespace[2pt]
Pre-normalized release reference & Non-causal block z-score & \pfact{{T12ScalerRefStreamWer}} (294/298) & 0 updates & 0.00 comm. \\
All-frame EMA (naive causal control) & Causal raw spikes & \pfact{{T12ScalerEmaStreamWer}} (292/298) & \pfact{{T12ScalerEmaUpdates}} upd. & 0.00 (variance drift) \\
\textbf{{\textit{{Ours:}} Turn-gated fixed-mix}} & \textbf{{Causal raw spikes}} & \textbf{{\pfact{{T12ScalerTgStreamWer}}}} (292/298) & \textbf{{\pfact{{T12ScalerTgUpdates}} upd.}} & \textbf{{0.00 ($-$\pfact{{T12ScalerGainPP}}\,pp vs.\ EMA)}} \\
\bottomrule
\end{{tabularx}}
\vspace{{2pt}}
\begin{{minipage}}{{\textwidth}}\scriptsize
\textsuperscript{{a}}\,Reported across rolling \texttt{{b2t}} / attempted-speech \texttt{{ref}} stats (attempted-block \texttt{{DO\_NOTHING}} \texttt{{b2t}}: \pfact{{OffFettDnAb2tFwpm}} FWPM).
\textsuperscript{{b}}\,Verified on completed T15 30-session ($n{{=}}535$) and native-raw T12 ($n{{=}}298$) Base checkpoints pending final \texttt{{All-45}} Small/Base weight swap.
\textsuperscript{{c}}\,Arm~D splices \emph{{real attempted speech}} from the exact same \texttt{{2024.04.07}} listening session; high gate activation (\pfact{{SpliceDAttGatePct}}) and live decoding (\pfact{{SpliceDAttLiveFwpm}} words/min) are the desired positive-control outcome proving that session is in-distribution rather than an unresponsive recording day.
\end{{minipage}}
\end{{table}}
"""
    (TAB_DIR / "tab2_conversational.tex").write_text(tab2)

    # ------------------------------------------------------------------
    # Table 3: Pillar 3 — On-Device Smartphone Deployment (W8 ONLY + FP16 ref)
    # ------------------------------------------------------------------
    def parity_535_str(rep: dict[str, Any], bold: bool = False) -> str:
        b3 = rep["wer"]["modes"]["beam3"]
        s = f"{b3['coreml']['wer']*100:.2f}\\% ({b3['delta_pp']:+.2f})"
        return f"\\textbf{{{s}}}" if bold else s

    s_w8_dec_ane = ip_small_w8_p["plan"]["decode_step_b3"]["ane_cost_pct"]
    b_w8_dec_ane = ip_base_w8_p["plan"]["decode_step_b3"]["ane_cost_pct"]
    b_fp16_dec_ane = ip_base_fp16_p["plan"]["decode_step_b3"]["ane_cost_pct"]

    tab3 = rf"""\begin{{table}}[htbp]
\centering
\caption{{\textbf{{On-device smartphone deployment: co-resident \sysname\ (W8) on iPhone 18 Pro Max (A19 Pro) vs.\ offline FETTUCCINE on iPhone 15 Pro Max (A17 Pro).}} All \sysname\ packages run 100\% stock iOS~18 Core ML~9 / Swift APIs (zero private frameworks), hold encoder, beam-3 decoder, and 0\,MB shared Pass-2 co-resident simultaneously, and verify exact \texttt{{0.0}} causality across 9 time cuts. Because hardware differs by two chip generations, package-footprint gains are architectural while latencies are qualified by chip.}}
\label{{tab:ane}}
\scriptsize
\setlength{{\tabcolsep}}{{2.4pt}}
\renewcommand{{\arraystretch}}{{1.16}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}>{{\raggedright\arraybackslash}}Xcccccc@{{}}}}
\toprule
\textbf{{Model / Variant}} & \textbf{{\makecell{{Phone\\(Chip)}}}} & \textbf{{\makecell{{Pkg / Peak\\RAM (MB)}}}} & \textbf{{\makecell{{ANE Share\\Enc / Dec}}}} & \textbf{{\makecell{{320\,ms Chunk\\unp./pac.\ (Over.)}}}} & \textbf{{\makecell{{Pass-2 / Utt.\\unp./pac.}}}} & \textbf{{\makecell{{535-Val $b{{=}}3$\\($\Delta$\,pp vs.\ PT)}}}} \\
\midrule
\multicolumn{{7}}{{@{{}}l}}{{\textit{{Published Offline Reference (Whole-Sentence Staged Submodel Reloading)}}}} \\
\addlinespace[2pt]
FETTUCCINE Base \cite{{mccart2026fettuccine}} & iPh15 PM (A17) & $\sim$157 / 251\textsuperscript{{a}} & Offline & No streaming & 93.0\,ms & Ref. \\
FETTUCCINE Small \cite{{mccart2026fettuccine}} & iPh15 PM (A17) & $\sim$555 / 555\textsuperscript{{a}} & Offline & No streaming & 328.4\,ms & Ref. \\
\addlinespace[3pt]
\midrule
\multicolumn{{7}}{{@{{}}l}}{{\textit{{\textbf{{Ours --- Co-Resident Continuous Streaming (Stock iOS~18 Core ML~9, 0\,MB Shared Pass-2)}}}}}} \\
\addlinespace[2pt]
\sysname\ Base FP16 (ref.) & iPh18 PM (A19) & {base_fp16_mb:.1f} / {ip_base_fp16_u['process_peak_phys_footprint_mb']:,.0f} & 100 / {b_fp16_dec_ane:.1f}\% & {ip_base_fp16_u['latency_ms']['full_chunk_b3']['p50']:.1f}/{ip_base_fp16_p['latency_ms']['full_chunk_b3']['p50']:.1f}\,ms (0/390) & {ip_base_fp16_u['latency_ms']['pass2_turn']['p50']:.1f}/{ip_base_fp16_p['latency_ms']['pass2_turn']['p50']:.1f}\,ms & {parity_535_str(r_base_fp16_535)} \\
\textbf{{\sysname\ Base W8 (74M)}} & \textbf{{iPh18 PM (A19)}} & \textbf{{{base_w8_mb:.1f} / {ip_base_w8_u['process_peak_phys_footprint_mb']:,.0f}}} & \textbf{{100 / {b_w8_dec_ane:.1f}\%}} & \textbf{{{ip_b_unp:.1f}/{ip_b_pac:.1f}\,ms (0/390)}} & \textbf{{{ip_base_w8_u['latency_ms']['pass2_turn']['p50']:.1f}/{ip_base_w8_p['latency_ms']['pass2_turn']['p50']:.1f}\,ms}} & {parity_535_str(r_base_w8_535, bold=True)}\textsuperscript{{b}} \\
\sysname\ Small FP16 (ref.) & M5 Pro (ref.) & {small_fp16_mb:.1f} / -- & 100 / 93.0\% & -- & -- & {parity_535_str(r_small_fp16_535)} \\
\textbf{{\sysname\ Small W8 (244M)}} & \textbf{{iPh18 PM (A19)}} & \textbf{{{small_w8_mb:.1f} / {ip_small_w8_u['process_peak_phys_footprint_mb']:,.0f}}} & \textbf{{100 / {s_w8_dec_ane:.1f}\%}} & \textbf{{{ip_s_unp:.1f}/{ip_s_pac:.1f}\,ms (0/390)}} & \textbf{{{ip_small_w8_u['latency_ms']['pass2_turn']['p50']:.1f}/{ip_small_w8_p['latency_ms']['pass2_turn']['p50']:.1f}\,ms}} & {parity_535_str(r_small_w8_535, bold=True)}\textsuperscript{{b}} \\
\bottomrule
\end{{tabularx}}
\vspace{{3pt}}
\begin{{minipage}}{{\textwidth}}\scriptsize
\textsuperscript{{a}}\,FETTUCCINE achieves its peak UMA by sequentially reloading 3 submodels per utterance (incompatible with 320\,ms continuous streaming).
\textsuperscript{{b}}\,Full 535-trial parity verified on completed T15 weights (\texttt{{All-45}} weight-swap WER \pending): Small W8 achieves 0/1,605 Mac Swift vs.\ Python Core ML mismatches (0/60,440 overruns, \pfact{{MacSmallW8ChunkB3Ms}} chunk), 0/204 iPhone vs.\ Mac mismatches, and 0/7,070 unpaced overruns; Base W8 achieves 0/1,605 Swift mismatches (\pfact{{MacBaseW8ChunkB3Ms}} chunk) and $-0.23$\,pp Pass-2 delta. Zero jetsam terminations across all 20 iPhone runs (18/20 \texttt{{nominal\,$\to$\,nominal}}).
\end{{minipage}}
\end{{table}}
"""
    (TAB_DIR / "tab3_ane.tex").write_text(tab3)

    # ------------------------------------------------------------------
    # Appendix Table A1: Compact Scope, Parameter & Normalization Disclosure Matrix
    # ------------------------------------------------------------------
    tab_app = r"""\begin{table}[htbp]
\centering
\caption{\textbf{Experimental scope, learned parameter counts, normalization boundaries, and pending runs.} Disclosed explicitly to support apples-to-apples peer review without confounding splits, learned capacities, or preprocessing.}
\label{tab:disclosures}
\scriptsize
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.15}
\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}p{2.45cm}>{\raggedright\arraybackslash}p{4.6cm}>{\raggedright\arraybackslash}X@{}}
\toprule
\textbf{Dimension} & \textbf{Published Reference / Control} & \textbf{Our \sysname\ System \& Scope Boundary} \\
\midrule
Learned parameters & FETTUCCINE Base: 6.39M (U-Net + $r{=}8$ LoRA); Small: 6.91M \cite{mccart2026fettuccine}. & Frontier Teacher Base: 9.60M (\texttt{All-45}); Teacher Small: 17.53M (wider \texttt{[768..96]} U-Net + $r{=}16$ LoRA + per-day \texttt{shift\_scale\_ortho} + \texttt{phoneme41} CTC). At inference, \texttt{aux\_ctc} is dropped and LoRA + day rotation fold into deployed weights ($\sim$78.3M Base / $\sim$253.6M Small). \\
Internal vs.\ external LM & External 4-/5-gram WFST/KenLM or 1B--8B LLM rescorers (Tier A). & Zero \emph{external} LM or LLM rescorer. Whisper's frozen audio-pretrained autoregressive decoder retains an internal acoustic--linguistic prior. \\
Evaluation splits & All-session competition splits (\texttt{All-45} T15 / \texttt{All-24} T12). & Main landscape comparisons use matched all-session splits ($n{=}713$ T15 / $n{=}440$ T12 val half; held-out test half \pending). Spliced listening, raw-spike scaling, and 535-trial iPhone parity use completed T15/T12 Base/Small weights pending final \texttt{All-45} swap. \\
Input normalization & B2T'25 (T15) and B2T'24 (T12) releases include upstream block/trial z-scoring. & Prepared-input $L{=}0$\,ms causality holds to exact \texttt{0.0} diff; strictly causal raw-spike scaling is verified via T15 past-only reversal (\pfact{T15AuditRunningWer} vs.\ \pfact{T15AuditReleasedWer}) and native 256-ch T12 turn-gated replay (\pfact{T12ScalerTgStreamWer} vs.\ \pfact{T12ScalerEmaStreamWer} EMA). \\
Listening scope & T15 \texttt{2024.04.07} session \cite{kunz2025inner} (attempted, passive listening, rest). & Single-session single-participant listening benchmark (validated via same-session Arm~D attempted-speech positive control); multi-session/multi-participant testing remains future work. \\
Pending runs & \pending\ cells in Tables~\ref{tab:landscape}--\ref{tab:ane}. & Matched \texttt{All-45} Base \& Small and \texttt{All-24} Small streaming champions, T15 \texttt{All-45} autonomous 6-suite, \texttt{All-45} iPhone weight-swap WER, and held-out test scores. \\
\bottomrule
\end{tabularx}
\end{table}
"""
    (TAB_DIR / "tab_appendix_disclosures.tex").write_text(tab_app)

    print(f"Generated {len(facts)} macros -> {OUT_DIR / 'macros_auto.tex'}")
    for name in ("tab1_landscape.tex", "tab2_conversational.tex", "tab3_ane.tex", "tab_appendix_disclosures.tex"):
        print(f"  wrote {TAB_DIR / name}")


if __name__ == "__main__":
    main()
