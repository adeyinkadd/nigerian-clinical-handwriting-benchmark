#!/usr/bin/env python3
"""
RQ5: descriptive comparison with Pather et al. (2026), arXiv:2604.16504.

Inputs:   results/tables/results_summary.csv   whole-record median normalised CER per model
Outputs:  results/tables/rq5_comparison.csv, results/figures/rq5_precedent.png

Pather et al. report median free-text-field CER over 49 South African maternity case records
(their Table 2). No per-form data is available, so the comparison is descriptive only.

Usage:  python scripts/evaluation/rq5_precedent.py [--root .]
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NAVY, BLUE, GREY = "#16324f", "#2a6db0", "#8f99b0"
# model family: (label, AMR model key, Pather et al. model, CER, WER)
PATHER = [("GPT", "gpt5", "GPT 5.4", 0.43, 0.56),
          ("Claude Sonnet", "claude_sonnet", "Sonnet 4.6", 0.37, 0.56),
          ("Claude Opus", "claude_opus", "Opus 4.6", 0.54, 0.72)]


def main(root):
    root = Path(root); T, F = root / "results/tables", root / "results/figures"; F.mkdir(parents=True, exist_ok=True)
    summ = pd.read_csv(T / "results_summary.csv").set_index("model")
    rows = [{"family": f, "pather_model": pm, "pather_cer": c, "pather_wer": w,
             "amr_cer": round(summ.loc[k, "cer_normalized"], 3), "amr_wer": round(summ.loc[k, "wer_normalized"], 3)}
            for f, k, pm, c, w in PATHER]
    d = pd.DataFrame(rows); d.to_csv(T / "rq5_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.2, 3.0)); y = np.arange(len(d))[::-1]
    for yi, r in zip(y, d.itertuples()):
        ax.plot([r.amr_cer, r.pather_cer], [yi, yi], color="#d5d8de", lw=3, zorder=1, solid_capstyle="round")
        ax.scatter(r.amr_cer, yi, s=110, color=BLUE, zorder=3, edgecolor="white")
        ax.scatter(r.pather_cer, yi, s=110, color=GREY, zorder=3, edgecolor="white")
        ax.text(r.amr_cer, yi + 0.28, f"{r.amr_cer:.2f}", ha="center", color=BLUE)
        ax.text(r.pather_cer, yi + 0.28, f"{r.pather_cer:.2f}", ha="center", color=NAVY)
    ax.set_yticks(y); ax.set_yticklabels(d.family); ax.set_xlim(0, 0.62); ax.set_ylim(-0.6, len(d) - 0.3)
    ax.set_xlabel("Median character error rate (lower = better)")
    ax.set_title("AMR error rates are lower than the South African study for all three model families", loc="left", fontsize=10)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="AMR (whole records)"),
                       Line2D([], [], marker="o", ls="", color=GREY, label="Pather et al. (free-text fields)")],
              loc="upper center", frameon=False, ncol=2, bbox_to_anchor=(0.5, -0.22))
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.savefig(F / "rq5_precedent.png", dpi=400, bbox_inches="tight"); plt.close(fig)
    print("wrote table and figure")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=".")
    main(ap.parse_args().root)
