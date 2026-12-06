#!/usr/bin/env python3
"""
RQ2: legibility tier and model CER.

Inputs:
    data/legibility_audit/ratings.csv         record_id, rater_a, rater_b (four-point scale)
    results/tables/scores_per_run.csv   per record x model x run CER/WER
Outputs:
    results/tables/rq2_legibility_tiers.csv   n records, median and mean CER per tier
    results/tables/rq2_legibility_test.csv    rater agreement and Kruskal-Wallis test
    results/figures/rq2_cer_by_legibility.png

Method
  1. Scale (Rodriguez-Vera et al. 2002): clearly legible, mostly legible, mostly illegible, illegible.
  2. Consensus tier per record: the less legible of the two ratings.
  3. Agreement between the two raters: linearly weighted Cohen's kappa and exact agreement.
  4. Record CER: normalised CER, median over runs for each model, then the mean over the seven models.
     Only records with output from all seven models are used (60 records).
  5. Tiers are compared with a Kruskal-Wallis test on record CER.

Usage:  python scripts/evaluation/rq2_legibility.py [--root .]
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import kruskal
from sklearn.metrics import cohen_kappa_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TIERS = ["Clearly legible", "Mostly legible", "Mostly illegible", "Illegible"]
RANK = {t: i for i, t in enumerate(TIERS)}
NAVY, BLUE, GREY = "#16324f", "#2a6db0", "#8f99b0"


def main(root):
    root = Path(root)
    tables, figures = root / "results/tables", root / "results/figures"
    ratings = pd.read_csv(root / "data/legibility_audit/ratings.csv").set_index("record_id")
    ratings = ratings.drop(index=["AMR_002", "AMR_059"], errors="ignore")
    a, b = ratings.rater_a.map(RANK), ratings.rater_b.map(RANK)
    kappa = cohen_kappa_score(a, b, weights="linear")
    exact = float((a == b).mean())
    tier = pd.concat([a, b], axis=1).max(axis=1).map(dict(enumerate(TIERS)))

    d = pd.read_csv(tables / "scores_per_run.csv")
    per_model = d.groupby(["record_id", "model"]).cer_normalized.median().unstack().dropna()
    cer = per_model.mean(axis=1).rename("cer")
    g = pd.concat([cer, tier.rename("tier")], axis=1, join="inner")

    rows = []
    for t in TIERS:
        x = g.loc[g.tier == t, "cer"]
        rows.append({"tier": t, "n_records": len(x), "median_cer": round(x.median(), 3), "mean_cer": round(x.mean(), 3)})
    pd.DataFrame(rows).to_csv(tables / "rq2_legibility_tiers.csv", index=False)

    H, p = kruskal(*[g.loc[g.tier == t, "cer"].values for t in TIERS])
    pd.DataFrame([{"rated_records": len(ratings), "weighted_kappa": round(kappa, 3), "exact_agreement": round(exact, 3),
                   "records_with_cer": len(g), "kruskal_H": round(H, 2), "kruskal_p": round(p, 3)}]
                 ).to_csv(tables / "rq2_legibility_test.csv", index=False)

    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, t in enumerate(TIERS):
        x = g.loc[g.tier == t, "cer"].values
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(x)), x, s=16, color=BLUE, alpha=0.55, linewidths=0)
        ax.plot([i - 0.28, i + 0.28], [np.median(x)] * 2, color=NAVY, lw=2.4)
    ax.set_xticks(range(len(TIERS)))
    ax.set_xticklabels([f"{t}\n(n = {int((g.tier == t).sum())})" for t in TIERS], fontsize=8)
    ax.set_ylabel("Record CER (mean of 7 models, normalised)", fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.margins(x=0.06, y=0.06)
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / "rq2_cer_by_legibility.png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print("wrote tables and figure")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    main(ap.parse_args().root)
