"""Experimental: split a very tall page into overlapping bands and stitch the transcripts.

Used for one long record (AMR_052) to test whether tiling helps when a model truncates
whole-page output. The reported benchmark transcribes whole pages; this is kept so the
experiment can be repeated.
"""
from difflib import SequenceMatcher
from pathlib import Path
from typing import List

from PIL import Image


def make_bands(img_path, out_dir, max_edge: int = 1500, overlap: float = 0.20) -> List[str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    if w > max_edge:
        im = im.resize((max_edge, int(h * max_edge / w)), Image.LANCZOS)
        w, h = im.size
    band_h = int(w * 0.75)
    stem = Path(img_path).stem
    if band_h >= h:
        p = out_dir / f"{stem}_b00.png"
        im.save(p)
        return [str(p)]
    step = int(band_h * (1 - overlap))
    paths = []
    for i, top in enumerate(range(0, h, step)):
        bot = min(top + band_h, h)
        if h - bot < band_h * 0.35:      # absorb a small remainder into the last band
            bot = h
        p = out_dir / f"{stem}_b{i:02d}.png"
        im.crop((0, top, w, bot)).save(p)
        paths.append(str(p))
        if bot == h:
            break
    return paths


def stitch(texts: List[str], thresh: float = 0.60, lookback: int = 8) -> str:
    """Join band transcripts, dropping leading lines that repeat the end of the previous band."""
    out: List[str] = []
    for t in texts:
        lines = [l for l in (t or "").split("\n") if l.strip()]
        if out:
            tail = [l.strip() for l in out[-lookback:]]
            while lines and any(SequenceMatcher(None, lines[0].strip(), s).ratio() > thresh for s in tail):
                lines.pop(0)
        out.extend(lines)
    return "\n".join(out).strip()
