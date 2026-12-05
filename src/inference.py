"""Image -> model -> raw text. Writes one JSON line per (model, record, run).

Resumable: rows that already succeeded are skipped, rows that failed are retried.
Every line is flushed to disk, so a crash or quota error never loses finished work.
"""
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


def transcribe_record(adapter, record: Dict, prompt: str) -> str:
    """Transcribe every page of a record in order and join the pages with a newline."""
    return "\n".join(adapter.generate(p, prompt) for p in record["image_paths"])


def _done_keys(out_path: Path) -> set:
    done = set()
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            r = json.loads(line)
            if not r.get("error"):
                done.add((r["model"], r["record_id"], r["run"]))
    return done


def run_models(models: Dict[str, type], records: List[Dict], out_path, prompt: str,
               runs: int = 3, pause: float = 0.3, free_between_models=None) -> Path:
    """Run every model over every record `runs` times, appending to a JSONL file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _done_keys(out_path)

    for name, cls in models.items():
        print(f"\n=== {name} ===")
        try:
            adapter = cls().load()
        except Exception as e:
            print(f"  load failed: {e}")
            continue
        for rec in records:
            for run in range(1, runs + 1):
                if (name, rec["record_id"], run) in done:
                    continue
                try:
                    text, error = transcribe_record(adapter, rec, prompt), None
                except Exception as e:
                    text, error = None, str(e)
                row = {"model": name, "model_version": cls.model_version, "record_id": rec["record_id"],
                       "run": run, "output": text, "error": error}
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                print(f"  {rec['record_id']} run{run}: {'OK' if error is None else 'ERR ' + error[:60]}")
                time.sleep(pause)
        del adapter
        if free_between_models:
            free_between_models()
    return out_path


def read_outputs(path) -> pd.DataFrame:
    """Load a JSONL results file into the raw-outputs table (successful rows only)."""
    rows = [json.loads(l) for l in Path(path).open(encoding="utf-8")]
    df = pd.DataFrame(rows)
    df = df[df["error"].isna() & df["output"].notna()]
    return df.drop_duplicates(subset=["record_id", "model", "run"], keep="last").reset_index(drop=True)
