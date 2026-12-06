# Repository Structure

```
nigerian-clinical-handwriting-benchmark/
├── README.md                  # what this is, how to reproduce the results
├── STRUCTURE.md               # this file
├── requirements.txt           # dependencies
├── LICENSE                    # MIT for the code
├── CITATION.cff               # how to cite this work
├── .gitignore                 # keeps keys, caches, large files out of git
├── .env.example               # template for API keys (copy to .env, never commit .env)
│
├── config/
│   ├── config.py              # run settings: temperature, seed, runs, record count
│   ├── prompt.txt             # the exact shared prompt
│   └── models.yaml            # model list + exact version strings per provider
│
├── src/
│   ├── corpus.py              # download the Hugging Face corpus, pair pages with truth
│   ├── inference.py           # image -> model -> raw text output (resumable JSONL)
│   ├── providers.py           # per-provider API wrappers (OpenAI/Anthropic/local)
│   ├── evaluate.py            # CER/WER via jiwer, coverage, results table
│   ├── normalize.py           # shared text normalisation rules (raw and minimal)
│   ├── truth_prep.py          # ground-truth extraction, cleaning and audit helpers
│   └── tiling.py              # band-split tall pages and stitch
│
├── notebooks/
│   ├── 00_setup_check.ipynb           # access check + one-record smoke test
│   ├── 01_run_frontier.ipynb          # proprietary models
│   ├── 02_run_opensource.ipynb        # open-source models
│   └── 03_merge_and_stratify.ipynb    # merge + score
│
├── scripts/
│   ├── get_dataset.py                 # download the Hugging Face dataset snapshot
│   └── evaluation/
│       ├── run_evaluation.py              # document-level CER/WER scoring
│       ├── auto_tag_ground_truth.py       # first-pass content-type tagging
│       ├── rq3_span_alignment.py          # align tagged spans to model output
│       ├── rq3_scoring_and_figures.py     # span scoring, tests, summary table, figures
│       ├── rq2_legibility.py              # legibility tiers vs CER
│       ├── rq1_rq4_model_tests.py         # Friedman test, frontier vs open-source
│       └── rq5_precedent.py               # comparison with Pather et al.
│
├── data/
│   ├── annotated_ground_truth/        # ground truth with DATE / DRUG_NAME / DOSE / VITALS_VALUE tags
│   └── legibility_audit/              # legibility ratings per record (ratings.csv)
│
├── results/
│   ├── tables/                # per-record scores, span scores, summary and test tables
│   └── figures/               # charts
│
└── docs/
    └── RESULTS.md             # results summary
```
