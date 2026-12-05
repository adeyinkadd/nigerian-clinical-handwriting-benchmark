import argparse
import os
import re
from difflib import SequenceMatcher

import jiwer
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

TAG_PATTERN = re.compile(r"\[(\w+)\](.*?)\[/\1\]", re.DOTALL)


def parse_annotated_gt(text):
    """
    Split annotated ground truth into (category, span_text) tuples
    covering the ENTIRE document — tagged spans plus the untagged
    narrative gaps between/around them.
    """
    spans = []
    pos = 0
    for m in TAG_PATTERN.finditer(text):
        if m.start() > pos:
            gap = text[pos:m.start()].strip()
            if gap:
                spans.append(("NARRATIVE", gap))
        spans.append((m.group(1).upper(), m.group(2).strip()))
        pos = m.end()
    if pos < len(text):
        gap = text[pos:].strip()
        if gap:
            spans.append(("NARRATIVE", gap))
    return spans


def find_best_match(span_text, model_output, search_step_div=4, size_tolerance=6, shift_tolerance=3):
    """
    Locate the substring within model_output most similar to span_text.

    Two-pass search:
      1. COARSE: slide a window sized to len(span_text) across the full
         model_output to find the approximate location of the best match.
      2. REFINE: around that location, try window lengths within
         +/- size_tolerance of len(span_text) (not a fixed padding —
         short spans and long spans both get searched at their own
         scale) and keep whichever length/position gives the highest
         similarity ratio.

    This avoids a fixed padding constant biasing CER upward for short
    spans (a flat +20 chars is ~250% of an 8-character date but only
    ~4% of a 500-character narrative block — same bug, wildly different
    impact by span length). Returned substring length varies with the
    actual best alignment instead of being span_length + constant.

    Still a heuristic, not exact alignment — spot-check a sample of
    matches before trusting results at scale.
    """
    n = len(span_text)
    if n == 0 or not model_output:
        return ""

    # --- coarse pass: find approximate location ---
    step = max(1, n // search_step_div)
    best_ratio, best_start = -1.0, 0
    for start in range(0, max(1, len(model_output)), step):
        window = model_output[start:start + n]
        if not window:
            continue
        ratio = SequenceMatcher(None, span_text, window).ratio()
        if ratio > best_ratio:
            best_ratio, best_start = ratio, start

    # --- refine pass: try nearby lengths and small position shifts ---
    best_ratio2, best_substr = -1.0, model_output[best_start:best_start + n]
    min_len = max(1, n - size_tolerance)
    max_len = n + size_tolerance
    for shift in range(-shift_tolerance, shift_tolerance + 1):
        s = max(0, best_start + shift)
        for length in range(min_len, max_len + 1):
            window = model_output[s:s + length]
            if not window:
                continue
            ratio = SequenceMatcher(None, span_text, window).ratio()
            if ratio > best_ratio2:
                best_ratio2, best_substr = ratio, window

    return best_substr


def score_spans(record_id, model, run, gt_spans, model_output):
    rows = []
    for category, gt_text in gt_spans:
        if not gt_text.strip():
            continue
        pred_text = find_best_match(gt_text, model_output)
        try:
            cer = jiwer.cer(gt_text, pred_text)
            wer = jiwer.wer(gt_text, pred_text)
        except Exception:
            cer, wer = np.nan, np.nan
        rows.append({
            "record_id": record_id, "model": model, "run": run,
            "category": category, "gt_span": gt_text,
            "pred_span": pred_text, "cer": cer, "wer": wer,
        })
    return rows


def build_span_level_results(annotated_dir, outputs_df):
    gt_cache = {}
    for record_id in outputs_df.record_id.unique():
        path = os.path.join(annotated_dir, f"{record_id}.txt")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            gt_cache[record_id] = parse_annotated_gt(f.read())

    all_rows = []
    for _, row in outputs_df.iterrows():
        rid = row["record_id"]
        if rid not in gt_cache:
            continue
        all_rows.extend(score_spans(rid, row["model"], row["run"],
                                     gt_cache[rid], row["output"]))
    return pd.DataFrame(all_rows)


def run_rq3_test(span_df, structured_categories=("DATE", "DRUG_NAME", "DOSE", "VITALS_VALUE")):
    """
    Collapse runs to per-record/model/group medians, then test whether
    error rates differ between structured content and narrative, per
    model, using paired Wilcoxon signed-rank (paired by record_id).
    """
    span_df = span_df.copy()
    span_df["group"] = span_df.category.apply(
        lambda c: "STRUCTURED" if c in structured_categories else "NARRATIVE"
    )

    per_record = (span_df.groupby(["record_id", "model", "group"])
                          .agg(cer=("cer", "median"), wer=("wer", "median"))
                          .reset_index())

    results = []
    for model, sub in per_record.groupby("model"):
        pivot = sub.pivot(index="record_id", columns="group", values="cer").dropna()
        if len(pivot) < 5:
            results.append({"model": model, "n_records": len(pivot),
                             "note": "too few paired records for a test"})
            continue
        stat, p = wilcoxon(pivot["STRUCTURED"], pivot["NARRATIVE"])
        results.append({
            "model": model, "n_records": len(pivot),
            "structured_median_cer": pivot["STRUCTURED"].median(),
            "narrative_median_cer": pivot["NARRATIVE"].median(),
            "wilcoxon_stat": stat, "p_value": p,
        })
    return pd.DataFrame(results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotated_dir", required=True,
                     help="Folder of <record_id>.txt annotated ground truth files")
    ap.add_argument("--outputs_csv", required=True,
                     help="merged_final_document_level.csv (record_id, model, run, output)")
    ap.add_argument("--result_csv", default="rq3_span_results_2.0.csv")
    ap.add_argument("--test_csv", default="rq3_test_results_2.0.csv")
    args = ap.parse_args()

    outputs_df = pd.read_csv(args.outputs_csv)
    span_df = build_span_level_results(args.annotated_dir, outputs_df)
    span_df.to_csv(args.result_csv, index=False)
    print(f"Wrote {len(span_df)} scored spans to {args.result_csv}")

    test_df = run_rq3_test(span_df)
    test_df.to_csv(args.test_csv, index=False)
    print(f"Wrote per-model test results to {args.test_csv}")
    print(test_df)


if __name__ == "__main__":
    main()
