"""Run settings shared by every notebook and script.

Everything that affects a reported number lives here, so a result can be traced
back to one place. Paths are resolved from environment variables so the same code
runs on a laptop, Colab, or Kaggle.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# --- corpus -----------------------------------------------------------------
DATASET_REPO = "Nigeria-Health-data-OCR-pipeline/African-Medical-Records"
DATASET_REVISION = "fa27d29dae4128ac45f035fd580928c84bec4e98"  # version 1.0

# Records whose handwriting spans several pages. Images are stored as
# htr/AMR_XXX_HTR_p1.png, _p2.png, ...; truth is one document-level file.
MULTIPAGE_RECORDS = {
    "AMR_002": 3,
    "AMR_013": 3,
    "AMR_018": 5,
    "AMR_045": 3,
    "AMR_052": 3,
}

# Excluded from scoring: the "truth" file was a copy of the handwritten image,
# so no typed transcript exists for this record.
EXCLUDED_RECORDS = {"AMR_059"}

# --- inference --------------------------------------------------------------
RUNS_PER_RECORD = 3
# Output limits. Claude and the open-source models stop at MAX_NEW_TOKENS; the GPT calls set no limit.
# No transcription in the results comes close to 2048 tokens (longest frontier output is about 4,000 characters).
MAX_NEW_TOKENS = 2048
TEMPERATURE = 0                    # where the API exposes it; open-source models use greedy decoding

PROMPT_PATH = REPO_ROOT / "config" / "prompt.txt"
MODELS_YAML = REPO_ROOT / "config" / "models.yaml"


def load_prompt() -> str:
    """The single shared prompt, read verbatim from config/prompt.txt."""
    return PROMPT_PATH.read_text(encoding="utf-8")


# --- paths ------------------------------------------------------------------
# Override with AMR_WORK_DIR (for example a mounted Drive folder on Colab).
WORK_DIR = Path(os.environ.get("AMR_WORK_DIR", REPO_ROOT / "work"))
CORPUS_DIR = WORK_DIR / "corpus"            # Hugging Face snapshot
RAW_DIR = REPO_ROOT / "results" / "raw"     # per-model JSONL outputs
MERGED_DIR = REPO_ROOT / "results" / "merged"
TABLES_DIR = REPO_ROOT / "results" / "tables"
