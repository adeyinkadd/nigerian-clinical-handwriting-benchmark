"""
Scores model outputs against the ground truth (raw and minimally normalised CER and WER).

Inputs:
    results/tables/model_outputs.csv        record_id, model, run, output
    data/annotated_ground_truth/AMR_*.txt   cleaned ground truth; the content-type tags are removed before scoring
Outputs (results/tables/):
    scores_per_run.csv       CER and WER per record x model x run
    scores_per_record.csv    the same, median over runs per record x model
    scores_by_model.csv      median and mean per model

Usage:  python scripts/evaluation/run_evaluation.py
"""
import os
import pandas as pd
import re, unicodedata
import jiwer
from pathlib import Path

# ============================================================
# Configuration
# ============================================================
DOC_LEVEL_FILE = os.environ.get("AMR_DOC_LEVEL_FILE", "results/tables/model_outputs.csv")
PROJECT_DIR = Path(os.environ.get("AMR_PROJECT_DIR", "."))   # root directory that holds results/ and data/
GT_DIR = PROJECT_DIR / "data" / "annotated_ground_truth"
TABLES = PROJECT_DIR / "results" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

# Records left out of scoring: AMR_059 has no valid typed transcript; AMR_002 has no Claude Sonnet
# output for pages 2-3, so it is dropped to keep all seven models on the same records.
EXCLUDED = {"AMR_002", "AMR_059"}

TAG_RE = re.compile(r"\[/?(?:DATE|DRUG_NAME|DOSE|VITALS_VALUE)\]")

# ============================================================
# GROUND TRUTH
# One cleaned text file per record; the span tags are stripped so the
# reference is the plain transcription.
# ============================================================
gt_index = {p.stem: p for p in sorted(GT_DIR.glob("AMR_*.txt"))}
print(f"Ground truth files: {len(gt_index)} in {GT_DIR}")
print()

# ============================================================
# NORMALIZATION — minimal only.
# Case and punctuation are NOT touched: both can be clinically
# meaningful (Mg vs mg, Na vs na, "BP 110/70" vs "BP 110-70").
# ============================================================

def normalize_minimal(text):
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = unicodedata.normalize("NFKC", str(text))   # unify encoding-identical chars
    text = " ".join(text.split())                       # collapse whitespace / newlines
    return text.strip()

def cer_wer_raw(ref, hyp):
    ref = "" if ref is None else str(ref)
    hyp = "" if hyp is None else str(hyp)
    if not ref.strip():
        return None, None
    return jiwer.cer(ref, hyp), jiwer.wer(ref, hyp)

def cer_wer_minimal(ref, hyp):
    ref_n, hyp_n = normalize_minimal(ref), normalize_minimal(hyp)
    if not ref_n:
        return None, None
    return jiwer.cer(ref_n, hyp_n), jiwer.wer(ref_n, hyp_n)

# ============================================================
# LOAD — model outputs (record_id, model, run, output)
# ============================================================
doc_level = pd.read_csv(DOC_LEVEL_FILE)
doc_level = doc_level[~doc_level["record_id"].isin(EXCLUDED)].copy()

print("=== Row counts per model (document-level) ===")
print(doc_level.groupby("model").size())
print()

gt_cache = {}

def get_gt(rid):
    if rid not in gt_cache:
        p = gt_index.get(rid)
        gt_cache[rid] = TAG_RE.sub("", p.read_text(encoding="utf-8")) if p else ""
    return gt_cache[rid]

# ============================================================
# SCORE EVERY DOCUMENT-LEVEL ROW (raw + minimal-normalized)
# ============================================================
rows = []
missing_gt = set()
for _, r in doc_level.iterrows():
    gt = get_gt(r["record_id"])
    if not gt:
        missing_gt.add(r["record_id"])
        continue
    cer_r, wer_r = cer_wer_raw(gt, r["output"])
    cer_m, wer_m = cer_wer_minimal(gt, r["output"])
    rows.append({
        "record_id": r["record_id"], "model": r["model"], "run": r["run"],
        "cer_raw": cer_r, "wer_raw": wer_r,
        "cer_normalized": cer_m, "wer_normalized": wer_m,
    })
scored = pd.DataFrame(rows)

if missing_gt:
    print(f"=== WARNING: no ground truth file found for {len(missing_gt)} record(s) — skipped ===")
    print(sorted(missing_gt))
    print()

# ============================================================
# PER-RUN AND PER-RECORD SCORES (raw and normalised side by side)
# ============================================================
scored.to_csv(TABLES / "scores_per_run.csv", index=False)

# per-record medians (runs collapsed) for both levels
per_record = (scored.groupby(["record_id","model"])
                    [["cer_raw","wer_raw","cer_normalized","wer_normalized"]]
                    .median().reset_index())
per_record.to_csv(TABLES / "scores_per_record.csv", index=False)

# ============================================================
# SUMMARY (median & mean)
# ============================================================
agg_dict = {
    "cer_raw": ["median", "mean"],
    "wer_raw": ["median", "mean"],
    "cer_normalized": ["median", "mean"],
    "wer_normalized": ["median", "mean"]
}
summary = scored.groupby("model").agg(agg_dict)
summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
summary["cer_drop_median"] = (summary["cer_raw_median"] - summary["cer_normalized_median"]).round(4)
summary["wer_drop_median"] = (summary["wer_raw_median"] - summary["wer_normalized_median"]).round(4)
summary["cer_drop_mean"] = (summary["cer_raw_mean"] - summary["cer_normalized_mean"]).round(4)
summary["wer_drop_mean"] = (summary["wer_raw_mean"] - summary["wer_normalized_mean"]).round(4)

summary.to_csv(TABLES / "scores_by_model.csv")

print("=== RAW vs MINIMALLY-NORMALIZED — median & mean per model ===")
print(summary.sort_values("cer_normalized_median").round(4))
