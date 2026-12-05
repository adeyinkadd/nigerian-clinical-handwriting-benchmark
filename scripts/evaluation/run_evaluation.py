import os
import pandas as pd
import re, unicodedata
import jiwer
from pathlib import Path

# ============================================================
# CONFIG — adjusted for current workspace
# ============================================================
DOC_LEVEL_FILE = os.environ.get("AMR_DOC_LEVEL_FILE", "results/tables/merged_final_document_level.csv")
GT_DIR = Path(os.environ.get("AMR_GT_DIR", "data/ground_truth"))   # local cache dir the HF download lands in
PROJECT_DIR = Path(os.environ.get("AMR_PROJECT_DIR", "."))   # <-- set this to wherever results/ should be written

# Create necessary directories
GT_DIR.mkdir(parents=True, exist_ok=True)
(PROJECT_DIR / "results").mkdir(parents=True, exist_ok=True)

HF_REPO_ID = "Nigeria-Health-data-OCR-pipeline/African-Medical-Records"
HF_REPO_TYPE = "dataset"
HF_TOKEN = None   # set to your HF token string (or os.environ["HF_TOKEN"]) if the repo is gated/private

# ============================================================
# DOWNLOAD GROUND TRUTH FROM HUGGING FACE
# Pulls the whole dataset repo into GT_DIR, then indexes every
# file whose name contains an AMR_### record id — regardless of
# how deep it's nested or what extension it uses — so get_gt()
# below doesn't need to assume one exact folder layout.
# Re-running this is safe/cheap: snapshot_download only
# re-downloads files that changed.
# ============================================================
from huggingface_hub import snapshot_download

def download_ground_truth():
    local_dir = snapshot_download(
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        token=HF_TOKEN,
        local_dir=str(GT_DIR),
    )
    return Path(local_dir)

def build_gt_index(root):
    """
    Map record_id -> file path for every AMR_### file found anywhere under root.
    The repo mixes ground-truth PDFs with handwritten/synthetic PDFs for the
    same record — when both match an id, prefer whichever path looks like the
    ground truth (contains 'truth'/'gt', or is .txt) over the handwritten one
    ('syn'/'handwritten'). This is a best-effort heuristic since the true
    on-disk layout wasn't visible from the dataset card — check the printed
    sample below on first run to confirm it's picking the right file per id.
    """
    index = {}
    pattern = re.compile(r"(AMR_\d+)")
    all_files = [p for p in Path(root).rglob("*") if p.is_file() and not any(part.startswith(".") for part in p.parts)]

    def looks_like_truth(p):
        s = str(p.relative_to(root)).lower()
        return p.suffix == ".txt" or "truth" in s or "_gt" in s

    for p in all_files:
        m = pattern.search(p.stem)
        if not m:
            continue
        rid = m.group(1)
        if rid not in index:
            index[rid] = p
        elif looks_like_truth(p) and not looks_like_truth(index[rid]):
            index[rid] = p  # swap in the one that looks like ground truth

    if not index:
        print("=== WARNING: no AMR_### filenames found in the downloaded repo ===")
        print(f"Downloaded {len(all_files)} files total. First 20 filenames seen:")
        for p in all_files[:20]:
            print(" ", p.relative_to(root))
        print("The repo's real naming convention doesn't match AMR_### — "
              "update the regex in build_gt_index() once you see the pattern above.")
    else:
        print("Sample of matched ground truth files (verify these are actually")
        print("the ground-truth side, not the handwritten side, for each id):")
        for rid, p in list(index.items())[:5]:
            print(f"  {rid} -> {p.relative_to(root)}")
    return index

print("=== Downloading/verifying ground truth from Hugging Face ===")
gt_root = download_ground_truth()
gt_index = build_gt_index(gt_root)
print(f"Indexed {len(gt_index)} ground truth files under {gt_root}")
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
# LOAD — document-level file is already merged & normalized:
# So: just load it, no further merging/concatenation needed.
# ============================================================
doc_level = pd.read_csv(DOC_LEVEL_FILE)

print("=== Row counts per model (document-level) ===")
print(doc_level.groupby("model").size())
print()

gt_cache = {}

def _extract_pdf_text(path):
    import fitz  # PyMuPDF
    doc = fitz.open(path)
    text = "\n".join(page.get_text() for page in doc)
    doc.close()
    return text

def get_gt(rid):
    if rid not in gt_cache:
        p = gt_index.get(rid)
        if not p or not p.exists():
            gt_cache[rid] = ""
        elif p.suffix.lower() == ".pdf":
            gt_cache[rid] = _extract_pdf_text(p)
        else:
            gt_cache[rid] = p.read_text(encoding="utf-8")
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
# FILE 1 — STANDALONE NORMALIZED
# ============================================================
standalone = (scored[["record_id","model","run","cer_normalized","wer_normalized"]]
              .rename(columns={"cer_normalized":"cer","wer_normalized":"wer"}))
standalone.to_csv(PROJECT_DIR / "results/results_normalized_STANDALONE.csv", index=False)

# ============================================================
# FILE 2 — EVERYTHING COMBINED (raw + normalized side by side)
# ============================================================
scored.to_csv(PROJECT_DIR / "results/results_ALL_COMBINED.csv", index=False)

# per-record medians (runs collapsed) for both levels
per_record = (scored.groupby(["record_id","model"])
                    [["cer_raw","wer_raw","cer_normalized","wer_normalized"]]
                    .median().reset_index())
per_record.to_csv(PROJECT_DIR / "results/results_per_record_ALL.csv", index=False)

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

summary.to_csv(PROJECT_DIR / "results/results_summary_ALL.csv")

print("=== RAW vs MINIMALLY-NORMALIZED — median & mean per model ===")
print(summary.sort_values("cer_normalized_median").round(4))
