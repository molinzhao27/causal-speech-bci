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
        "SIRLOIN Base W8\n(co-resident + 0 MB P2)",
        "FETTUCCINE Small\n(offline, staged reload)",
        "SIRLOIN Small W8\n(co-resident + 0 MB P2)",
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
        "SIRLOIN Base W8 Pass-2\n(iPh18 / A19, paced)",
        "SIRLOIN Small W8 Pass-2\n(iPh18 / A19, paced)",
        "SIRLOIN Base W8 Chunk\n(iPh18 / A19, paced)",
        "SIRLOIN Small W8 Chunk\n(iPh18 / A19, paced)",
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


def main() -> None:
    make_fig1_ane()
    print(f"Generated figure in {FIG_DIR}: fig1_ane_footprint.pdf")


if __name__ == "__main__":
    main()
