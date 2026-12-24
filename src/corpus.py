"""Download the AMR corpus from Hugging Face and pair images with ground truth."""
import re
from pathlib import Path
from typing import Dict, List, Optional

from huggingface_hub import snapshot_download

from config import config

_ID = re.compile(r"(AMR_\d+)", re.IGNORECASE)
_PAGE = re.compile(r"_p(\d+)$", re.IGNORECASE)


def record_id(path) -> str:
    """'AMR_002' from 'AMR_002_HTR_p2.png' or 'AMR_002.txt'."""
    m = _ID.search(Path(path).stem)
    return m.group(1).upper() if m else Path(path).stem.upper()


def _page_number(path) -> int:
    m = _PAGE.search(Path(path).stem)
    return int(m.group(1)) if m else 1


def download_corpus(local_dir: Optional[Path] = None, revision: Optional[str] = None) -> Path:
    """Fetch the dataset snapshot at `revision`, by default config.DATASET_REVISION."""
    path = snapshot_download(
        repo_id=config.DATASET_REPO,
        repo_type="dataset",
        local_dir=str(local_dir or config.CORPUS_DIR),
        revision=revision or config.DATASET_REVISION,
    )
    return Path(path)


def load_records(corpus_dir: Path) -> List[Dict]:
    """Return one dict per record: {record_id, image_paths (page order), gt_path}.

    Records with no truth file and excluded records are dropped.
    """
    htr, truth = corpus_dir / "htr", corpus_dir / "truth"
    if not (htr.is_dir() and truth.is_dir()):
        raise FileNotFoundError(f"expected htr/ and truth/ under {corpus_dir}")

    images: Dict[str, List[Path]] = {}
    for p in htr.glob("*.png"):
        images.setdefault(record_id(p), []).append(p)
    gt = {record_id(p): p for p in truth.glob("*.txt")}

    records = []
    for rid in sorted(images):
        if rid in config.EXCLUDED_RECORDS or rid not in gt:
            continue
        pages = sorted(images[rid], key=_page_number)
        records.append({"record_id": rid, "image_paths": [str(p) for p in pages], "gt_path": str(gt[rid])})
    return records


def load_truth(records: List[Dict]) -> Dict[str, str]:
    return {r["record_id"]: Path(r["gt_path"]).read_text(encoding="utf-8") for r in records}
