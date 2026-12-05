#!/usr/bin/env python3
"""
RQ1 model test and RQ4 frontier vs open-source comparison.

Inputs:
    results/tables/scores_per_run.csv   per record x model x run CER/WER
Outputs:
    results/tables/rq1_model_test.csv              Friedman test across the seven models
    results/tables/rq4_frontier_vs_open_source.csv median and mean CER per group, paired Wilcoxon test
    results/figures/rq4_frontier_vs_open_source.png

Method
  1. Normalised CER, median over runs for each record and model.
  2. Only records with output from all seven models are used (60 records).
  3. RQ1: Friedman test across the seven models, with records as blocks.
  4. RQ4: for each record, the mean CER of the four frontier models (GPT-5, GPT-4o, Claude Opus, Claude Sonnet)
     and of the three open-source models (Qwen3-VL, OlmoOCR, PaddleOCR-VL), compared with a paired Wilcoxon test.

Usage:  python scripts/evaluation/rq1_rq4_model_tests.py [--root .]
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FRONTIER = ["gpt5", "gpt4o", "claude_opus", "claude_sonnet"]
OPEN = ["qwen3_vl", "olmocr", "paddleocr_vl"]
NAVY, BLUE, TEAL = "#16324f", "#2a6db0", "#31998f"


def main(root):
    root = Path(root)
    tables, figures = root / "results/tables", root / "results/figures"
    d = pd.read_csv(tables / "scores_per_run.csv")
    m = d.groupby(["record_id", "model"]).cer_normalized.median().unstack().dropna()

    chi2, p = friedmanchisquare(*[m[c].values for c in FRONTIER + OPEN])
    pd.DataFrame([{"models": 7, "records": len(m), "friedman_chi2": round(chi2, 1), "p": f"{p:.1e}"}]
                 ).to_csv(tables / "rq1_model_test.csv", index=False)

    f, o = m[FRONTIER].mean(axis=1), m[OPEN].mean(axis=1)
    pw = wilcoxon(f, o).pvalue
    pd.DataFrame([
        {"group": "Frontier", "models": len(FRONTIER), "records": len(m), "median_cer": round(f.median(), 3),
         "mean_cer": round(f.mean(), 3), "paired_wilcoxon_p": f"{pw:.1e}"},
        {"group": "Open-source", "models": len(OPEN), "records": len(m), "median_cer": round(o.median(), 3),
         "mean_cer": round(o.mean(), 3), "paired_wilcoxon_p": f"{pw:.1e}"},
    ]).to_csv(tables / "rq4_frontier_vs_open_source.csv", index=False)

    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    for i, (x, c) in enumerate([(f.values, BLUE), (o.values, TEAL)]):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(x)), x, s=16, color=c, alpha=0.55, linewidths=0)
        ax.plot([i - 0.28, i + 0.28], [np.median(x)] * 2, color=NAVY, lw=2.4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Frontier\n(4 models)", f"Open-source\n(3 models)"], fontsize=8)
    ax.set_ylabel("Record CER (mean of models in group, normalised)", fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.margins(x=0.2, y=0.06)
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / "rq4_frontier_vs_open_source.png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print("wrote tables and figure")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    main(ap.parse_args().root)
