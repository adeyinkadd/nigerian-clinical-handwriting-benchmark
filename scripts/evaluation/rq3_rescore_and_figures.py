#!/usr/bin/env python3
"""
Corrected RQ1 summary, RQ3 re-scoring and the two result figures.

Inputs  (results/tables/):
    results_ALL_COMBINED.csv         per record x model x run CER/WER (raw and normalised)
    merged_final_document_level.csv  model outputs (record_id, model, run, output)
    rq3_span_results_2.0.csv         spans scored by rq3_content_type_pipeline_2.0.py
Outputs (results/tables/, results/figures/):
    results_summary_corrected.csv, rq3_span_results_rescored.csv,
    rq3_test_results_corrected.csv, group_comparison_cer.png, rq3_drug_vs_narrative.png

What this fixes relative to the first Antigravity run
  1. One median definition everywhere: median over the 3 runs per record, then median across records.
  2. Dumbbell chart values are reproduced from the saved span data. The narrative dot is the median
     narrative CER on the same 29 records that contain drug names.
  3. DATE, DOSE and VITALS_VALUE spans are scored as exact match (no partial credit, 50 mg != 500 mg).
     A span counts as correct when its text (ignoring case and whitespace) occurs in the model output
     with digit boundaries, as many times as it occurs in the ground truth for that record.
     DRUG_NAME keeps typo-tolerant CER, NARRATIVE keeps CER.

Usage:  python scripts/evaluation/rq3_rescore_and_figures.py [--tables results/tables] [--figures results/figures]
"""
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

EXACT = ["DATE", "DOSE", "VITALS_VALUE"]
MODELS = ["gpt5", "claude_opus", "claude_sonnet", "qwen3_vl", "gpt4o", "olmocr", "paddleocr_vl"]
NAME = {"gpt5": "GPT-5", "claude_opus": "Claude Opus", "claude_sonnet": "Claude Sonnet", "qwen3_vl": "Qwen3-VL",
        "gpt4o": "GPT-4o", "olmocr": "OlmoOCR", "paddleocr_vl": "PaddleOCR-VL"}
FRONTIER = {"gpt5", "claude_opus", "claude_sonnet", "gpt4o"}
NAVY, BLUE, TEAL, RED, GREEN, GREY = "#16324f", "#2a6db0", "#31998f", "#e23d3d", "#2a9d6f", "#8f99b0"


def holm(p):
    p = np.array(p, float); order = np.argsort(p); n = len(p); adj = np.empty(n); run = 0.0
    for i, k in enumerate(order):
        run = max(run, (n - i) * p[k]); adj[k] = min(1.0, run)
    return adj


def span_pattern(gt):
    g = re.sub(r"\s+", "", str(gt).lower())
    if not g:
        return None, ""
    body = r"\s*".join(re.escape(c) for c in g)
    return re.compile(r"(?<![\d.])" + body + r"(?!\d|\.\d)"), g


def score_exact(spans, outputs):
    out = {(r.record_id, r.model, r.run): str(r.output).lower() for r in outputs.itertuples()}
    spans = spans.copy(); spans["score"] = np.nan
    sel = spans[spans.category.isin(EXACT)]
    for (rid, mdl, run, _cat), g in sel.groupby(["record_id", "model", "run", "category"]):
        text = out.get((rid, mdl, run), ""); seen = {}
        for idx, row in g.iterrows():
            pat, key = span_pattern(row.gt_span)
            n_found = len(pat.findall(text)) if pat else 0
            used = seen.get(key, 0)
            spans.loc[idx, "score"] = 0.0 if used < n_found else 1.0
            seen[key] = used + 1
    m = ~spans.category.isin(EXACT)
    spans.loc[m, "score"] = spans.loc[m, "cer"]
    return spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="results/tables"); ap.add_argument("--figures", default="results/figures")
    a = ap.parse_args(); T, F = Path(a.tables), Path(a.figures); F.mkdir(parents=True, exist_ok=True)

    comb = pd.read_csv(T / "results_ALL_COMBINED.csv")
    outputs = pd.read_csv(T / "merged_final_document_level.csv")
    spans = pd.read_csv(T / "rq3_span_results_2.0.csv")

    # --- 1. one median definition
    agg = comb.groupby(["model", "record_id"])[["cer_raw", "wer_raw", "cer_normalized", "wer_normalized"]].median().reset_index()
    summ = agg.groupby("model")[["cer_raw", "wer_raw", "cer_normalized", "wer_normalized"]].median()
    summ["n_records"] = agg.groupby("model").record_id.nunique()
    summ["cer_norm_median_all_rows_old_table"] = comb.groupby("model").cer_normalized.median()
    summ = summ.loc[MODELS]; summ.round(6).to_csv(T / "results_summary_corrected.csv")

    # --- 3. exact-match re-scoring and per-category tests against narrative
    s = score_exact(spans, outputs)
    s.to_csv(T / "rq3_span_results_rescored.csv", index=False)
    g = s.groupby(["model", "record_id", "category"]).score
    rec = g.mean().rename("mean").to_frame().join(g.median().rename("median")).reset_index()
    rec["rec_err"] = np.where(rec.category.isin(EXACT), rec["mean"], rec["median"])
    rows = []
    for mdl in MODELS:
        r = rec[rec.model == mdl]; nar = r[r.category == "NARRATIVE"].set_index("record_id").rec_err
        for cat in ["DATE", "DRUG_NAME", "DOSE", "VITALS_VALUE"]:
            c = r[r.category == cat].set_index("record_id").rec_err
            j = pd.concat([c.rename("c"), nar.rename("n")], axis=1).dropna()
            try: st, p = wilcoxon(j.c, j.n)
            except ValueError: st, p = np.nan, np.nan
            rows.append(dict(model=mdl, category=cat,
                             metric="exact-match error rate" if cat in EXACT else "median CER",
                             n_records=len(j), category_median=j.c.median(), narrative_median_cer=j.n.median(),
                             wilcoxon_stat=st, p_value=p))
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p_value.fillna(1)); t.to_csv(T / "rq3_test_results_corrected.csv", index=False)

    # --- figure 1
    d = summ.cer_normalized.sort_values()
    fig, ax = plt.subplots(figsize=(7.2, 3.6)); y = np.arange(len(d))[::-1]
    cols = [BLUE if m in FRONTIER else (RED if m == "paddleocr_vl" else TEAL) for m in d.index]
    ax.barh(y, d.values, color=cols, height=0.62)
    for yi, v in zip(y, d.values): ax.text(v + 0.004, yi, f"{v:.3f}", va="center", fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([NAME[m] for m in d.index]); ax.set_xlim(0, 0.43)
    ax.set_xlabel("Median character error rate, normalised (lower = better)")
    ax.set_title("Frontier models lead; PaddleOCR-VL is the clear outlier among open-source models", loc="left")
    ax.legend(handles=[Line2D([], [], marker="s", ls="", color=c, label=l) for c, l in
              [(BLUE, "Frontier"), (TEAL, "Open-source"), (RED, "Open-source outlier")]], loc="lower right", bbox_to_anchor=(1, 0.2), frameon=False)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.savefig(F / "group_comparison_cer.png", dpi=400, bbox_inches="tight"); plt.close(fig)

    # --- figure 2 (dumbbell)
    db = t[t.category == "DRUG_NAME"].set_index("model").sort_values("narrative_median_cer")
    fig, ax = plt.subplots(figsize=(7.2, 3.9)); yy = np.arange(len(db))[::-1]
    for yi, (m, r) in zip(yy, db.iterrows()):
        ax.plot([r.category_median, r.narrative_median_cer], [yi, yi], color="#d5d8de", lw=3, zorder=1, solid_capstyle="round")
        ax.scatter(r.category_median, yi, s=110, color=GREEN, zorder=3, edgecolor="white")
        ax.scatter(r.narrative_median_cer, yi, s=110, color=GREY, zorder=3, edgecolor="white")
        if m == "paddleocr_vl":
            ax.text(r.category_median - 0.02, yi, f"{r.category_median:.2f}", ha="right", va="center", color=GREEN, fontweight="bold")
            ax.text(r.narrative_median_cer + 0.02, yi, f"{r.narrative_median_cer:.2f}", ha="left", va="center", color=NAVY, fontweight="bold")
        else:
            ax.text(r.category_median, yi + 0.3, f"{r.category_median:.2f}", ha="center", color=GREEN)
            ax.text(r.narrative_median_cer, yi + 0.3, f"{r.narrative_median_cer:.2f}", ha="center", color=NAVY)
    ax.set_yticks(yy); ax.set_yticklabels([NAME[m] for m in db.index]); ax.set_xlim(-0.03, 0.62); ax.set_ylim(-0.7, len(db) - 0.3)
    ax.set_xlabel("Median character error rate (lower = better)")
    ax.set_title("Drug names are transcribed far better than prose, except by PaddleOCR-VL", loc="left")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=GREEN, label="Drug names"),
                       Line2D([], [], marker="o", ls="", color=GREY, label="Narrative text")],
              loc="upper right", bbox_to_anchor=(1, 0.98), frameon=False)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.savefig(F / "rq3_drug_vs_narrative.png", dpi=400, bbox_inches="tight"); plt.close(fig)
    print("wrote corrected tables and figures")


if __name__ == "__main__":
    main()
