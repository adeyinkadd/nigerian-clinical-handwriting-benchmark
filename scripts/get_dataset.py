#!/usr/bin/env python3
"""
Download the Hugging Face dataset snapshot for local use.

Usage:
    pip install huggingface-hub
    python scripts/get_dataset.py --repo_id Nigeria-Health-data-OCR-pipeline/African-Medical-Records --out_dir data/

Notes:
- If the dataset is large, this will download all files to the specified out_dir.
- You can set HF authentication via the HF_TOKEN env var or `huggingface-cli login` if access is restricted.
"""
import argparse
from huggingface_hub import snapshot_download


def main():
    p = argparse.ArgumentParser(description="Download a Hugging Face dataset snapshot")
    p.add_argument("--repo_id", default="Nigeria-Health-data-OCR-pipeline/African-Medical-Records",
                   help="Hugging Face dataset id, e.g. owner/dataset-name")
    p.add_argument("--out_dir", default="data", help="Local directory to download into")
    p.add_argument("--repo_type", default="dataset", help="Repository type (default: dataset)")
    args = p.parse_args()

    print(f"Downloading {args.repo_id} -> {args.out_dir} ...")
    path = snapshot_download(repo_id=args.repo_id, repo_type=args.repo_type, local_dir=args.out_dir)
    print("Downloaded dataset to:", path)


if __name__ == "__main__":
    main()
