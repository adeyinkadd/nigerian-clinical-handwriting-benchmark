"""CER / WER scoring and the helpers that build the results table."""
from typing import Callable, Optional

import jiwer
import pandas as pd

from src.normalize import norm_minimal, norm_raw


def cer_wer(reference, hypothesis, norm: Callable = norm_minimal):
    """Return (CER, WER) after applying `norm` to both strings; (None, None) if the reference is empty."""
    ref, hyp = norm(reference), norm(hypothesis)
    if not ref:
        return None, None
    return jiwer.cer(ref, hyp), jiwer.wer(ref, hyp)


def coverage(reference, hypothesis) -> float:
    """Length of the output relative to the truth. Values far below 1 flag truncated outputs."""
    return len(norm_minimal(hypothesis)) / max(len(norm_minimal(reference)), 1)


def score_outputs(outputs: pd.DataFrame, truth: dict) -> pd.DataFrame:
    """Score every row of a raw-outputs table.

    outputs : columns record_id, model, run, output
    truth   : {record_id: ground-truth text}
    Records without truth are skipped. Both raw and minimally normalised scores are kept.
    """
    rows = []
    for r in outputs.itertuples():
        if r.record_id not in truth:
            continue
        ref = truth[r.record_id]
        cer_r, wer_r = cer_wer(ref, r.output, norm_raw)
        cer_n, wer_n = cer_wer(ref, r.output, norm_minimal)
        rows.append({
            "record_id": r.record_id, "model": r.model, "run": r.run,
            "cer_raw": cer_r, "wer_raw": wer_r,
            "cer_norm": cer_n, "wer_norm": wer_n,
            "coverage": coverage(ref, r.output),
        })
    return pd.DataFrame(rows)


def median_by_model(scores: pd.DataFrame, columns=("cer_raw", "cer_norm", "wer_norm")) -> pd.DataFrame:
    out = scores.groupby("model")[list(columns)].median().sort_values("cer_norm").round(4)
    if {"cer_raw", "cer_norm"} <= set(out.columns):
        out["drop"] = (out["cer_raw"] - out["cer_norm"]).round(4)
    return out
