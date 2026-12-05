"""Text normalisation rules used before scoring.

Two views of every output are scored and both are reported:
  * norm_raw     : Unicode NFC and trimmed edges only (what the model actually produced)
  * norm_minimal : raw + typographic punctuation mapped to ASCII + whitespace collapsed
Case and word content are never altered, so a misread letter always counts as an error.
"""
import unicodedata

_SUBS = {
    "“": '"', "”": '"',    # curly double quotes
    "‘": "'", "’": "'",    # curly single quotes
    "–": "-", "—": "-",    # en and em dash
    "−": "-",                   # minus sign
    " ": " ",                   # non-breaking space
}


def norm_raw(text) -> str:
    if text is None or isinstance(text, float):   # None or NaN from pandas
        return ""
    return unicodedata.normalize("NFC", str(text)).strip()


def norm_minimal(text) -> str:
    text = norm_raw(text)
    for bad, good in _SUBS.items():
        text = text.replace(bad, good)
    return " ".join(text.split())
