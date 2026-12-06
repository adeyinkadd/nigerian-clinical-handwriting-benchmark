"""
Locate each annotated ground-truth span in each model output and write the aligned spans.

Ground truth files (<record_id>.txt) carry inline tags: [DATE], [DRUG_NAME], [DOSE], [VITALS_VALUE].
Untagged text is NARRATIVE. Each span is matched to the closest window in the model output
(difflib similarity, coarse pass then refinement) and scored with CER/WER.
Exact-match scoring and the statistical tests are in rq3_scoring_and_figures.py.

Usage:
    python scripts/evaluation/rq3_span_alignment.py \
        --annotated_dir data/annotated_ground_truth \
        --outputs_csv results/tables/model_outputs.csv \
        --result_csv results/tables/rq3_span_alignment.csv
"""
import argparse
import os
import re
from difflib import SequenceMatcher

import jiwer
import numpy as np
import pandas as pd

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

    Coarse pass: slide a window of len(span_text) across the output.
    Refinement: around the best position, try window lengths within +/- size_tolerance
    and small position shifts, and keep the highest similarity ratio.
    The window length scales with the span, so short and long spans are matched at their own size.
    This is a heuristic alignment.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotated_dir", required=True,
                     help="Folder of <record_id>.txt annotated ground truth files")
    ap.add_argument("--outputs_csv", required=True,
                     help="model_outputs.csv (record_id, model, run, output)")
    ap.add_argument("--result_csv", default="rq3_span_alignment.csv")
    args = ap.parse_args()

    outputs_df = pd.read_csv(args.outputs_csv)
    outputs_df = outputs_df[~outputs_df["record_id"].isin({"AMR_002", "AMR_059"})]
    span_df = build_span_level_results(args.annotated_dir, outputs_df)
    span_df.to_csv(args.result_csv, index=False)
    print(f"Wrote {len(span_df)} scored spans to {args.result_csv}")


if __name__ == "__main__":
    main()
