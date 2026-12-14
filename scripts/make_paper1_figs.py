#!/usr/bin/env python3
"""Generate publication-grade Helvetica Neue vector figure for Paper 1 (SIRLOIN, W8 only, CPU-only)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
P1_RES = REPO / "results/paper1"
FIG_DIR = REPO / "writeup/paper1/figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Typography & clean aesthetic
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_PURPLE = "#7A5195"
C_ORANGE = "#D55E00"
C_LIGHT = "#CBD5E1"


def load_json(p: Path) -> Any:
    return json.loads(p.read_text())


def pkg_mb(rep: dict[str, Any]) -> float:
    return sum(v["total_bytes"] for v in rep["sizes"]["packages"].values()) / 1e6


def make_fig1_ane() -> None:
    """Clean 2-panel comparison: FETTUCCINE (offline, iPhone 15 PM) vs. SIRLOIN W8 (co-resident, iPhone 18 PM)."""
    cm_root = P1_RES / "coreml_hillclimb"
    r_b_w8 = load_json(cm_root / "base_final/reports_535/final_ane_bc1s_matmul4d_w8_CPU_AND_NE_535val/report.json")
    r_s_w8 = load_json(cm_root / "small_trained/reports_535/small_trained_ane_bc1s_matmul4d_w8_CPU_AND_NE_535val/report.json")

    ip_dir = cm_root / "iphone19_3/reports"
    ip_b_w8_u = load_json(ip_dir / "base_final_w8_64val_NE_unpaced.json")
    ip_b_w8_p = load_json(ip_dir / "base_final_w8_4val_NE_paced.json")
    ip_s_w8_u = load_json(ip_dir / "small_trained_w8_64val_NE_unpaced.json")
    ip_s_w8_p = load_json(ip_dir / "small_trained_w8_4val_NE_paced_clean.json")

    s_mb = pkg_mb(r_s_w8)
    b_mb = pkg_mb(r_b_w8)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.70), dpi=300)

    # Panel A: Architectural Package Footprint (MB, Hardware-Independent; Base -> Small)
    labels_a = [
        "FETTUCCINE Base\n(offline, staged reload)",
        "Causal-Whisper Base W8\n(co-resident + 0 MB P2)",
        "FETTUCCINE Small\n(offline, staged reload)",
        "Causal-Whisper Small W8\n(co-resident + 0 MB P2)",
    ]
    vals_a = [157.0, b_mb, 555.0, s_mb]
    cols_a = [C_LIGHT, C_BLUE, C_LIGHT, C_BLUE]
    y_a = np.arange(len(labels_a))
    bars_a = ax1.barh(y_a, vals_a, color=cols_a, edgecolor="#334155", linewidth=0.55, height=0.56)
    ax1.invert_yaxis()
    for b, v in zip(bars_a, vals_a):
        fw = "bold" if v in (s_mb, b_mb) else "normal"
        ax1.text(v + 10, b.get_y() + b.get_height() / 2, f"{v:.1f} MB", va="center", fontsize=7.6, fontweight=fw)
    ax1.set_yticks(y_a)
    ax1.set_yticklabels(labels_a, fontsize=7.4)
    ax1.set_xlabel("On-Device Package Size (MB, Hardware-Independent)")
    ax1.set_title("A. Co-Resident Footprint vs. Offline Reloading")
    ax1.set_xlim(0, 680)
    ax1.grid(axis="x", color="#E5E7EB", lw=0.6)
    ax1.set_axisbelow(True)

    # Panel B: Smartphone Latency (ms; Base -> Small, explicitly labeling iPh15/A17 vs. iPh18/A19)
    labels_b = [
        "FETTUCCINE Base\n(iPh15 / A17, offline utt.)",
        "FETTUCCINE Small\n(iPh15 / A17, offline utt.)",
        "Causal-Whisper Base W8 Pass-2\n(iPh18 / A19, paced)",
        "Causal-Whisper Small W8 Pass-2\n(iPh18 / A19, paced)",
        "Causal-Whisper Base W8 Chunk\n(iPh18 / A19, paced)",
        "Causal-Whisper Small W8 Chunk\n(iPh18 / A19, paced)",
    ]
    vals_b = [
        93.0,
        328.4,
        ip_b_w8_p["latency_ms"]["pass2_turn"]["p50"],
        ip_s_w8_p["latency_ms"]["pass2_turn"]["p50"],
        ip_b_w8_p["latency_ms"]["full_chunk_b3"]["p50"],
        ip_s_w8_p["latency_ms"]["full_chunk_b3"]["p50"],
    ]
    cols_b = [C_LIGHT, C_LIGHT, C_PURPLE, C_PURPLE, C_BLUE, C_BLUE]
    y_b = np.arange(len(labels_b))
    bars_b = ax2.barh(y_b, vals_b, color=cols_b, edgecolor="#334155", linewidth=0.55, height=0.58)
    ax2.axvline(320.0, color=C_ORANGE, ls="--", lw=1.05)
    ax2.text(312.0, 2.05, "320 ms real-time\nchunk budget\n(0/390 overruns)", ha="right", va="center",
             fontsize=6.9, color=C_ORANGE, fontweight="bold")
    ax2.invert_yaxis()
    for idx, (b, v) in enumerate(zip(bars_b, vals_b)):
        fw = "bold" if idx >= 4 else "normal"
        extra = ""
        if idx == 4:
            extra = f" ({ip_b_w8_u['latency_ms']['full_chunk_b3']['p50']:.1f} unp.)"
        elif idx == 5:
            extra = f" ({ip_s_w8_u['latency_ms']['full_chunk_b3']['p50']:.1f} unp.)"
        ax2.text(v + 6, b.get_y() + b.get_height() / 2, f"{v:.1f} ms{extra}", va="center", fontsize=7.2, fontweight=fw)
    ax2.set_yticks(y_b)
    ax2.set_yticklabels(labels_b, fontsize=7.2)
    ax2.set_xlabel("Median Latency p50 (ms, Stock Core ML)")
    ax2.set_title("B. Streaming Chunk & Pass-2 Latency (Chip-Qualified)")
    ax2.set_xlim(0, 425)
    ax2.grid(axis="x", color="#E5E7EB", lw=0.6)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=2.1)
    fig.savefig(FIG_DIR / "fig1_ane_footprint.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_ane_footprint.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def make_fig2_causality_gap_ig() -> None:
    """Publication-grade 4-panel Differentiable Causality-Gap & Neural-Patch Attribution figure."""
    import csv
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    cg_dir = P1_RES / "causality_gap_t15_v2_beam2"
    summary = load_json(cg_dir / "summary.json")
    npz = np.load(cg_dir / "showcase_trials.npz", allow_pickle=True)

    # Read exact Trial 75 "peace" row for audited completeness errors & cross-attn pad-sink mass
    peace_row: dict[str, Any] = {}
    with (cg_dir / "per_word_attribution.csv").open() as f:
        for row in csv.DictReader(f):
            if row.get("trial_id") == "75" and row.get("word") == "peace":
                peace_row = row
                break

    med_err_pct = float(summary["ig_completeness_summary"]["median_rel_err"]) * 100.0
    off_err_pct = float(peace_row["offline_ig_completeness_error"]) * 100.0
    cau_err_pct = float(peace_row["causal_ig_completeness_error"]) * 100.0
    pad_sink_pct = float(peace_row["attention_pad_sink_mass"]) * 100.0
    causal_end_lo = float(peace_row["causal_end_log_odds"])

    # Trial 75 arrays
    words75 = [str(w) for w in npz["trial_75/word"]]
    starts75 = npz["trial_75/start_ms"] / 1000.0
    ends75 = npz["trial_75/end_ms"] / 1000.0
    emits75 = npz["trial_75/emission_ms"] / 1000.0
    i_peace = words75.index("peace")
    i_mind = words75.index("mind")
    off_ig75 = npz["trial_75/offline_ig"][i_peace].astype(float)
    cau_ig75 = npz["trial_75/causal_ig"][i_peace].astype(float)
    attn75 = npz["trial_75/attention"][i_peace].astype(float) * 100.0
    horiz_mean = npz["trial_75/margin_horizons"][i_peace].astype(float)
    horiz_min = npz["trial_75/margin_horizons_min"][i_peace].astype(float)
    horiz_max = npz["trial_75/margin_horizons_max"][i_peace].astype(float)
    future_mind_nats = float(off_ig75[49:53].sum())

    # Trial 303 arrays
    words303 = [str(w) for w in npz["trial_303/word"]]
    starts303 = npz["trial_303/start_ms"] / 1000.0
    ends303 = npz["trial_303/end_ms"] / 1000.0
    emits303 = npz["trial_303/emission_ms"] / 1000.0
    off_ig303 = np.abs(npz["trial_303/offline_ig"].astype(float))
    cau_ig303 = np.abs(npz["trial_303/causal_ig"].astype(float))

    fig = plt.figure(figsize=(7.3, 4.85), dpi=300)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.20, 1.0], width_ratios=[1.34, 1.0],
                  hspace=0.45, wspace=0.38)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC1 = fig.add_subplot(gs[1, 0])
    axC2 = fig.add_subplot(gs[1, 1])

    # ---- Panel A: Trial 75 Signed Differentiable Patch IG vs Causal Frontier ----
    patch_t = (np.arange(len(off_ig75)) + 0.5) * 0.32
    mask_a = (patch_t >= 8.5) & (patch_t <= 19.2)
    t_sub = patch_t[mask_a]
    off_sub = off_ig75[mask_a]
    cau_sub = cau_ig75[mask_a]
    att_sub = attn75[mask_a]

    # Highlight "peace" and "mind" speech spans
    axA.axvspan(starts75[i_peace], ends75[i_peace], color="#DBEAFE", alpha=0.72, zorder=0)
    axA.axvspan(starts75[i_mind], ends75[i_mind], color="#FEF3C7", alpha=0.80, zorder=0)
    axA.axhline(0.0, color="#64748B", lw=0.65, zorder=1)
    axA.axvline(emits75[i_peace], color="#B91C1C", ls="--", lw=1.05, zorder=4)

    bar_cols = [C_BLUE if v >= 0 else "#7DD3FC" for v in off_sub]
    axA.bar(t_sub, off_sub, width=0.27, color=bar_cols, edgecolor="#1E3A8A", linewidth=0.35, zorder=2)
    axA.plot(t_sub, cau_sub, color="#DC2626", lw=1.15, marker="o", markersize=2.3, zorder=5)

    # Secondary axis for Whisper Cross-Attention (%) aligned so 0% sits cleanly on y=0.0
    axA2 = axA.twinx()
    axA2.spines["top"].set_visible(False)
    axA2.spines["right"].set_visible(True)
    axA2.spines["right"].set_color(C_PURPLE)
    axA2.spines["right"].set_linewidth(0.75)
    axA2.plot(t_sub, att_sub, color=C_PURPLE, ls=":", lw=1.25, zorder=3)
    # Align 0% on axA2 with 0.0 on axA (ylim -2.25..2.35 => ratio 2.25/2.35)
    axA2.set_ylim(-30.6, 32.0)
    axA2.set_yticks([0, 10, 20, 30])
    axA2.tick_params(axis="y", colors=C_PURPLE, labelsize=7.2)
    axA2.set_ylabel("Cross-Attn (%)", color=C_PURPLE, fontsize=7.6, labelpad=3)

    # Word labels along top of Panel A
    for idx_w in range(4, len(words75)):
        mid_t = 0.5 * (starts75[idx_w] + ends75[idx_w])
        col_w = C_BLUE if idx_w == i_peace else ("#B45309" if idx_w == i_mind else "#475569")
        fw_w = "bold" if idx_w in (i_peace, i_mind) else "normal"
        axA.text(mid_t, 2.04, words75[idx_w], ha="center", va="bottom", fontsize=7.0,
                 color=col_w, fontweight=fw_w)

    axA.annotate(
        f'Future "mind" patches\n(+{future_mind_nats:.2f} nats for "peace")',
        xy=(16.32, 1.50), xytext=(10.55, 1.38),
        fontsize=6.7, fontweight="bold", color="#9A3412", ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec=C_ORANGE, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.05, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )

    axA.set_xlim(8.5, 19.2)
    axA.set_ylim(-2.25, 2.35)
    axA.set_yticks([-2, -1, 0, 1, 2])
    axA.set_xlabel("Time in trial (s; 320 ms neural patches)", fontsize=7.6)
    axA.set_ylabel("Signed IG (nats: peace − piece)", fontsize=7.6)
    axA.set_title('A. Trial 75 ("...peace of mind"): Patch IG vs. Causal Frontier', fontsize=8.3, pad=6)

    # Clean compact legend placed strictly in lower-left below zero (zero line overlap)
    leg_handles = [
        Patch(fc=C_BLUE, ec="#1E3A8A", lw=0.4, label=f"Offline IG > 0 (err {off_err_pct:.2f}%)"),
        Patch(fc="#7DD3FC", ec="#1E3A8A", lw=0.4, label='Offline IG < 0 ("piece")'),
        Line2D([0], [0], color="#DC2626", lw=1.15, marker="o", ms=2.5, label=f"Causal L=0 IG (err {cau_err_pct:.2f}%, 0 post-emit)"),
        Line2D([0], [0], color=C_PURPLE, ls=":", lw=1.25, label=f"Cross-Attn ({pad_sink_pct:.1f}% in pad sink)"),
        Line2D([0], [0], color="#B91C1C", ls="--", lw=1.05, label="Causal emission (16.00 s)"),
    ]
    axA.legend(
        handles=leg_handles, loc="lower left", bbox_to_anchor=(0.01, 0.01),
        ncol=1, fontsize=5.8, frameon=True, facecolor="white", framealpha=0.96,
        edgecolor="#CBD5E1", handlelength=1.4, labelspacing=0.18, borderpad=0.28,
    )

    # ---- Panel B: Multi-Donor Counterfactual Horizon (K=5) ----
    x_h = np.arange(len(horiz_mean))
    h_labels = ["-320", "0", "160", "320", "640", "1280", "1920", "2560", r"$\infty$"]
    axB.axhline(0.0, color="#334155", lw=0.8, zorder=1)
    axB.axhline(causal_end_lo, color="#DC2626", ls="--", lw=1.05, zorder=2,
                label=f"Causal L=0 at emit ({causal_end_lo:.2f} nats)")
    axB.fill_between(x_h, horiz_min, horiz_max, color=C_BLUE, alpha=0.20, zorder=2,
                     label="Min–Max across K=5 silence donors")
    axB.plot(x_h, horiz_mean, color=C_BLUE, lw=1.6, marker="o", markersize=3.5, zorder=3,
             label="Offline log-odds (peace − piece)")

    axB.annotate(
        'All 5/5 donors flip at d* = 1,920 ms\n(−2.46 to +2.09 nats as "mind" arrives)',
        xy=(6, horiz_mean[6]), xytext=(2.85, 2.55),
        fontsize=6.4, fontweight="bold", color="#9A3412", ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec=C_ORANGE, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.05),
        zorder=5,
    )
    axB.set_xticks(x_h)
    axB.set_xticklabels(h_labels, fontsize=6.7, rotation=32, ha="right")
    axB.set_ylim(-4.8, 3.85)
    axB.set_xlabel("Future neural context past word end (ms)", fontsize=7.6)
    axB.set_ylabel("Log-odds: log P(peace) − log P(piece)", fontsize=7.6)
    axB.set_title("B. Trial 75 Counterfactual Horizon (K=5)", fontsize=8.3, pad=6)
    axB.grid(axis="y", color="#E5E7EB", lw=0.55)
    axB.set_axisbelow(True)
    axB.legend(loc="lower right", fontsize=5.8, frameon=True, facecolor="white",
               framealpha=0.96, edgecolor="#CBD5E1", handlelength=1.4, labelspacing=0.22, borderpad=0.3)

    # ---- Panels C1 & C2: Trial 303 |IG| Heatmaps (Offline bleed vs Causal staircase) ----
    n_p303 = off_ig303.shape[1]
    t_edges = np.arange(n_p303 + 1) * 0.32
    vmax_off = np.percentile(off_ig303, 98.5)
    vmax_cau = np.percentile(cau_ig303, 98.5)

    for axC, mat, cmap, vmax, title in [
        (axC1, off_ig303, "Blues", vmax_off, 'C1. Trial 303 ("...early morning walk"): Offline |IG| (Rightward Bleed)'),
        (axC2, cau_ig303, "Reds", vmax_cau, r"C2. Causal L=0 |IG| (Lower-Triangular, $\partial y / \partial x_{\mathrm{future}} = 0$)"),
    ]:
        axC.pcolormesh(t_edges, np.arange(len(words303) + 1) - 0.5, mat,
                       cmap=cmap, vmin=0.0, vmax=vmax, shading="flat", rasterized=True)
        for iw in range(len(words303)):
            axC.plot([starts303[iw], ends303[iw]], [iw, iw], color="#10B981", lw=1.9,
                     solid_capstyle="butt", zorder=4)
            axC.plot([emits303[iw], emits303[iw]], [iw - 0.45, iw + 0.45], color="#111827",
                     lw=1.25, zorder=5)
        axC.set_ylim(len(words303) - 0.5, -0.5)
        axC.set_xlim(1.0, 14.5)
        axC.set_yticks(np.arange(len(words303)))
        axC.set_yticklabels([f'"{w}"' for w in words303], fontsize=7.2)
        axC.set_xlabel("Time in trial (s; 320 ms neural patches)", fontsize=7.5)
        axC.set_title(title, fontsize=7.7, pad=5)
        c_handles = [
            Line2D([0], [0], color="#10B981", lw=2.0, label="Aligned word span"),
            Line2D([0], [0], color="#111827", lw=1.25, label="Causal emit time"),
        ]
        axC.legend(handles=c_handles, loc="lower left", fontsize=6.0, frameon=True,
                   facecolor="white", framealpha=0.92, edgecolor="#E2E8F0",
                   handlelength=1.4, labelspacing=0.2, borderpad=0.28)

    fig.suptitle(
        f"End-to-End Differentiable Causality-Gap & Neural-Patch Attribution — Brain-to-Text '25 "
        f"(T15, Matched Beam=2, Cohort Median IG Error = {med_err_pct:.2f}%)",
        fontsize=8.6, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(left=0.085, right=0.975, top=0.90, bottom=0.09)
    fig.savefig(FIG_DIR / "fig2_causality_gap_ig.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_causality_gap_ig.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


def main() -> None:
    make_fig1_ane()
    make_fig2_causality_gap_ig()
    print(f"Generated figures in {FIG_DIR}: fig1_ane_footprint.pdf, fig2_causality_gap_ig.pdf")


if __name__ == "__main__":
    main()
