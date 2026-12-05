"""Ground-truth preparation and audit helpers.

The typed transcripts were authored as Word/PDF files. These helpers turn them into
plain-text references and check the corpus for known failure modes. Every correction
is explicit and listed in TYPO_FIXES so the data-quality audit can be reported in the paper.
"""
import hashlib
import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

# Exact-match, auditable typo corrections. Never auto-correct with a spellchecker:
# clinical abbreviations (HTN, SCA, EUCr) would be false positives. Check the exact
# characters with repr() first, since Word often uses curly quotes (U+2019).
TYPO_FIXES: Dict[str, List[Tuple[str, str]]] = {
    "AMR_009": [("Dosen’t smoke nor drink", "Doesn’t smoke nor drink")],
}


def extract_pdf_text(pdf_path) -> str:
    """Text of a PDF via poppler's `pdftotext -layout` (needs poppler-utils)."""
    r = subprocess.run(["pdftotext", "-layout", str(pdf_path), "-"], capture_output=True)
    return r.stdout.decode("utf-8", errors="replace")


def spaced_out(text: str) -> float:
    """Fraction of single-character tokens. High values mean broken PDF spacing."""
    toks = text.split()
    return sum(len(w) == 1 for w in toks) / max(len(toks), 1)


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\x0c", "\n")                         # PDF page break
    text = text.replace("​", "")                          # zero-width space
    text = text.replace("SpO■", "SpO₂")              # failed glyph for the subscript 2
    text = re.sub(r"•(?=\s*[cC])", "°", text)        # bullet mis-extracted for the degree sign
    text = "\n".join(l.rstrip() for l in text.split("\n"))
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()


def is_tabular(line: str) -> bool:
    return bool(re.search(r"\S {3,}\S", line)) or "|" in line


def is_structural(line: str) -> bool:
    s = line.strip()
    return (not s or s.endswith(":") or bool(re.match(r"^[-•●*]\s", s))
            or bool(re.match(r"^\d+[\.\)]\s", s)) or is_tabular(line))


def unwrap(text: str, min_wrap: int = 60) -> str:
    """Re-join sentences that the PDF layout broke across lines. Structural lines are kept as is."""
    out, buf = [], ""

    def flush():
        nonlocal buf
        if buf:
            out.append(buf)
            buf = ""

    for line in text.split("\n"):
        if is_structural(line):
            flush()
            out.append(line.rstrip())
            continue
        s = line.strip()
        if buf and len(buf) >= min_wrap and not buf.rstrip().endswith((".", ":", "?", "!")):
            buf += " " + s
        else:
            flush()
            buf = s
    flush()
    text = "\n".join(out)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()


def unwrap_file(text: str) -> str:
    """Unwrap prose; leave table-like documents untouched."""
    if sum(is_tabular(l) for l in text.split("\n")) >= 2:
        return text.strip()
    return unwrap(text)


def apply_typo_fixes(record_id: str, text: str) -> str:
    for old, new in TYPO_FIXES.get(record_id, []):
        if old not in text:
            print(f"WARNING: expected string not found in {record_id}: {old!r}")
            continue
        text = text.replace(old, new)
    return text


def strip_blank_lines(text: str) -> str:
    """Remove blank lines left by empty Word table cells."""
    return "\n".join(l for l in text.split("\n") if l.strip())


def prepare_truth(pdf_path, record_id: str) -> str:
    """PDF -> cleaned, unwrapped, typo-fixed plain text, ready to use as a reference."""
    return apply_typo_fixes(record_id, unwrap_file(clean(extract_pdf_text(pdf_path)))) + "\n"


# --------------------------------------------------------------------- audit --
def md5(path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def find_duplicate_files(paths: List[Path]) -> Dict[str, List[Path]]:
    """Group files with byte-identical content. Used to catch a truth file that is a copy of its image."""
    groups: Dict[str, List[Path]] = {}
    for p in paths:
        groups.setdefault(md5(p), []).append(Path(p))
    return {h: ps for h, ps in groups.items() if len(ps) > 1}


def audit_truth_dir(truth_dir) -> List[Dict]:
    """One row per truth file: length, spacing damage, form feeds, empty files."""
    rows = []
    for p in sorted(Path(truth_dir).glob("AMR_*.txt")):
        t = p.read_text(encoding="utf-8")
        rows.append({"record_id": p.stem, "chars": len(t.strip()), "spaced": round(spaced_out(t), 2),
                     "form_feed": "\x0c" in t, "empty": not t.strip()})
    return rows
