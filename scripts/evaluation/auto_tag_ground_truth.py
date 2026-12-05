import argparse
import csv
import os
import re

# ---------------------------------------------------------------
# Extend this list with anything specific to your corpus/context
# before running — the more complete it is, the fewer manual
# review items you'll have.
# ---------------------------------------------------------------
DRUG_LIST = [
    "paracetamol", "panadol", "ibuprofen", "diclofenac", "aspirin",
    "amoxicillin", "amoxiclav", "augmentin", "ampiclox", "ampicillin",
    "cloxacillin", "flucloxacillin", "penicillin", "ceftriaxone",
    "cefuroxime", "cefixime", "metronidazole", "flagyl", "gentamicin",
    "erythromycin", "azithromycin", "ciprofloxacin", "doxycycline",
    "artemether", "lumefantrine", "coartem", "artesunate", "chloroquine",
    "quinine", "fansidar", "sulfadoxine", "pyrimethamine",
    "folic acid", "ferrous sulphate", "ferrous sulfate", "haematinics",
    "vitamin b complex", "vitamin c", "multivitamin",
    "ors", "oral rehydration salt", "zinc sulphate",
    "hydralazine", "methyldopa", "nifedipine", "labetalol",
    "magnesium sulphate", "mgso4", "oxytocin", "misoprostol",
    "diazepam", "phenobarbitone", "phenytoin",
    "hydrocortisone", "dexamethasone", "prednisolone",
    "salbutamol", "aminophylline",
    "omeprazole", "ranitidine", "metoclopramide",
    "tetanus toxoid", "tt injection",
    "normal saline", "dextrose saline", "ringers lactate", "iv fluids",
    "clarithromycin", "carbimazole", "propranolol", "lisinopril", "torsemide",
    "furosemide", "nitrofurantoin", "pcm", "aldomet", "keppra", "montelukast",
    "gxm", "sulbactam", "hydrochlorothiazide", "fesolate", "amlodipine"
]

DATE_PATTERNS = [
    r"\b\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}\b",
    r"\b\d{1,2}(st|nd|rd|th)?\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
    r"[a-z]*\s+\d{2,4}\b",
    r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{2,4}\b",
    r"\b\d{1,2}:\d{2}\s*(?:am|pm|AM|PM)?\b",
]

# VITALS_VALUE: match label+value together, but only the VALUE group
# (named 'val') gets tagged — the label ("BP:", "Temp:") stays
# untagged narrative context. Python's re module doesn't support
# variable-width lookbehind, so we match both and use the group span.
VITALS_VALUE_PATTERNS = [
    r"\bBP[\s\-\:\–]*(?P<val>\d{2,3}\s*/\s*\d{2,3}(?:\s*mmHg)?)",
    r"\b(?:Temp|T)[:\s\-\_\–]*(?:of\s*)?(?P<val>\d{2}(?:\.\d+)?\s*(?:°C|C|℃)?)",
    r"\b(?:PR|Pulse(?:\s*Rate)?|HR)[:\s\-\_\–]*(?P<val>\d{2,3}\s*(?:bpm|/min)?)",
    r"\bRR[:\s\-\_\–]*(?P<val>\d{1,2}\s*(?:/min|cpm|rpm)?)",
    r"\b(?:SpO2|Sp02|O2\s*sat)(?:\s+is)?[:\s\-\_\–]*(?P<val>\d{2,3}\s*%?)",
    r"\b(?:Wt|Weight|birth\s*weight)[:\s\-\_\–]*(?:of\s*)?(?P<val>\d{1,3}(?:\.\d+)?\s*(?:kg)?)",
]

# DOSE units that follow a number, used both to tag doses attached to a
# known drug name AND to detect drug-name candidates missing from the
# dictionary (a capitalized word immediately before one of these is
# almost certainly a drug, dictionary or not).
DOSE_UNIT_PATTERN = r"\d+\.?\d*\s*(mg|mcg|g|ml|iu|units?|mg/kg|mcg/kg)\b"
DOSE_RE = re.compile(DOSE_UNIT_PATTERN, re.IGNORECASE)

# a capitalized word immediately (within a few chars) before a dose
# unit — used to catch drug names NOT in DRUG_LIST instead of silently
# dropping them.
DRUG_CANDIDATE_BY_DOSE_RE = re.compile(
    r"\b([A-Z][a-zA-Z]{2,})\b(?=[\s,]{0,3}" + DOSE_UNIT_PATTERN + r")",
)

FREQUENCY_HINT_RE = re.compile(
    r"\b(od|bd|tds|qds|prn|stat|IV|IM|PO|SC)\b", re.IGNORECASE
)

# bare numbers near clinical-sounding context that don't match the
# strict labelled VITALS_VALUE patterns — flagged for review, not
# auto-tagged, since they could be vitals or something unrelated.
BARE_NUMBER_NEAR_CONTEXT = re.compile(
    r"\b(temp|bp|pulse|pr|rr|hr|spo2|wt|weight)\b[^.\n]{0,15}?\b\d+\b",
    re.IGNORECASE,
)


def compile_all(patterns):
    return [re.compile(p, re.IGNORECASE) for p in patterns]


DATE_RE = compile_all(DATE_PATTERNS)
VITALS_VALUE_RE = compile_all(VITALS_VALUE_PATTERNS)
DRUG_NAME_RE = re.compile(
    r"\b(" + "|".join(re.escape(d) for d in DRUG_LIST) + r")\b",
    re.IGNORECASE,
)


def find_matches(text, patterns, category):
    """
    Return list of (start, end, category) for all non-overlapping matches.
    If a pattern defines a named group 'val', only that group's span is
    used (so a label like "BP:" isn't included in the tagged span) —
    otherwise the full match span is used.
    """
    matches = []
    for pat in patterns:
        for m in pat.finditer(text):
            if "val" in pat.groupindex:
                span_text = m.group("val")
                if span_text and span_text.strip():
                    matches.append((m.start("val"), m.end("val"), category))
            elif m.group(0).strip():
                matches.append((m.start(), m.end(), category))
    return matches


def find_dose_matches(text):
    """
    DOSE spans: a number+unit that immediately follows a known DRUG_NAME
    match. Returns list of (start, end, 'DOSE').
    """
    matches = []
    for drug_m in DRUG_NAME_RE.finditer(text):
        tail = text[drug_m.end():drug_m.end() + 15]
        dose_m = DOSE_RE.match(tail.lstrip())
        if dose_m:
            offset = drug_m.end() + (len(tail) - len(tail.lstrip()))
            matches.append((offset, offset + len(dose_m.group(0)), "DOSE"))
    return matches


def resolve_overlaps(matches):
    """Sort by start, drop overlapping matches (keep first/longest)."""
    matches = sorted(matches, key=lambda x: (x[0], -(x[1] - x[0])))
    resolved = []
    last_end = -1
    for start, end, cat in matches:
        if start >= last_end:
            resolved.append((start, end, cat))
            last_end = end
    return resolved


def auto_tag_text(text):
    """
    Returns (tagged_text, review_items) where review_items is a list
    of dicts describing uncertain spans NOT auto-tagged.
    """
    matches = []
    matches += find_matches(text, DATE_RE, "DATE")
    matches += find_matches(text, VITALS_VALUE_RE, "VITALS_VALUE")
    matches += [(m.start(), m.end(), "DRUG_NAME") for m in DRUG_NAME_RE.finditer(text)]
    matches += find_dose_matches(text)
    matches = resolve_overlaps(matches)

    # build tagged text by inserting brackets from the end backwards
    # (so earlier offsets stay valid)
    tagged = text
    for start, end, cat in sorted(matches, key=lambda x: -x[0]):
        tagged = (
            tagged[:start] + f"[{cat}]" + tagged[start:end] + f"[/{cat}]" + tagged[end:]
        )

    covered = [(s, e) for s, e, _ in matches]

    def is_covered(start, end):
        return any(s <= start and end <= e for s, e in covered)

    review_items = []

    # Drug candidates: any capitalized word sitting right before a dose
    # unit, regardless of whether it's in DRUG_LIST. This is the fix
    # for the v1 silent-miss problem — unrecognized drugs now surface
    # here instead of vanishing with no trace.
    for m in DRUG_CANDIDATE_BY_DOSE_RE.finditer(text):
        if not is_covered(m.start(1), m.end(1)):
            in_dict = m.group(1).lower() in [d.lower() for d in DRUG_LIST]
            review_items.append({
                "span": m.group(1), "suggested_category": "DRUG_NAME",
                "reason": "capitalized word before a dosage unit, not in dictionary"
                          if not in_dict else "matched dictionary but check span boundary",
                "context": text[max(0, m.start() - 20):m.end() + 30].replace("\n", " "),
            })

    # bare numbers near clinical-sounding keywords that didn't match the
    # strict VITALS_VALUE label+unit pattern
    for m in BARE_NUMBER_NEAR_CONTEXT.finditer(text):
        num_matches = list(re.finditer(r"\d+", m.group(0)))
        if num_matches:
            num_m = num_matches[-1]
            num_start = m.start() + num_m.start()
            num_end = m.start() + num_m.end()
            if is_covered(num_start, num_end):
                continue
        if not is_covered(m.start(), m.end()):
            review_items.append({
                "span": m.group(0), "suggested_category": "VITALS_VALUE",
                "reason": "number near clinical keyword, format not standard",
                "context": text[max(0, m.start() - 30):m.end() + 30].replace("\n", " "),
            })

    return tagged, review_items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True,
                     help="Folder of plain, untagged <record_id>.txt ground truth files")
    ap.add_argument("--tagged_dir", required=True,
                     help="Output folder for auto-tagged files")
    ap.add_argument("--review_csv", default="uncertain_matches.csv")
    args = ap.parse_args()

    os.makedirs(args.tagged_dir, exist_ok=True)
    all_review_rows = []

    files = sorted(f for f in os.listdir(args.raw_dir) if f.endswith(".txt"))
    if not files:
        print(f"No .txt files found in {args.raw_dir}")
        return

    for fname in files:
        record_id = fname[:-4]
        with open(os.path.join(args.raw_dir, fname), encoding="utf-8") as f:
            raw_text = f.read()

        tagged_text, review_items = auto_tag_text(raw_text)

        with open(os.path.join(args.tagged_dir, fname), "w", encoding="utf-8") as f:
            f.write(tagged_text)

        for item in review_items:
            item["record_id"] = record_id
            all_review_rows.append(item)

    with open(args.review_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["record_id", "span", "suggested_category", "reason", "context"]
        )
        writer.writeheader()
        writer.writerows(all_review_rows)

    print(f"Auto-tagged {len(files)} records -> {args.tagged_dir}/")
    print(f"Flagged {len(all_review_rows)} uncertain spans for your review -> {args.review_csv}")
    print("Next: open the review CSV, check each row, and manually add brackets")
    print("in tagged_dir/ for anything real. Then run rq3_content_type_pipeline.py.")


if __name__ == "__main__":
    main()
