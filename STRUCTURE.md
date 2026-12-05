# Repository Structure (annotated)

```
amr-benchmark/
│
├── README.md                  # what this is, how to reproduce every number
├── STRUCTURE.md               # this file
├── requirements.txt           # pinned dependencies
├── LICENSE                    # MIT for the code
├── CITATION.cff               # how to cite this work
├── .gitignore                 # keeps keys, caches, large files out of git
├── .env.example               # template for API keys (copy to .env, never commit .env)
│
├── config/
│   ├── config.py              # run settings: temperature, seed, runs, record count
│   ├── prompt.txt             # THE exact shared prompt — single source of truth
│   └── models.yaml            # model list + exact version strings per provider
│
├── src/
│   ├── __init__.py
│   ├── corpus.py              # download the Hugging Face corpus, pair pages with truth
│   ├── inference.py           # image -> model -> raw text output (resumable JSONL)
│   ├── providers.py           # per-provider API wrappers (OpenAI/Google/Anthropic/local)
│   ├── evaluate.py            # CER/WER via jiwer, coverage, results table
│   ├── normalize.py           # shared text normalisation rules (raw and minimal)
│   ├── truth_prep.py          # ground-truth extraction, cleaning and audit helpers
│   ├── tiling.py              # experimental: band-split tall pages and stitch
│   ├── stratify.py            # apply legibility tier + content-type tags
│   └── stats.py               # medians, bootstrap CIs, significance tests
│
├── notebooks/
│   ├── 00_setup_check.ipynb           # access check + one-record smoke test
│   ├── 01_run_frontier.ipynb          # Member 1: proprietary models
│   ├── 02_run_opensource.ipynb        # Member 2: open-source models
│   ├── 03_merge_and_stratify.ipynb    # Member 4: merge + apply tags
│   ├── 04_stats_and_tables.ipynb      # Member 4: stats + results tables
│   └── 05_figures.ipynb               # Member 3: charts
│
├── data/
│   ├── README.md              # points to the Hugging Face corpus, explains structure
│   ├── samples/               # a few example records for smoke-testing
│   ├── legibility_audit/      # audit output: per-record tiers, Fleiss' Kappa
│   └── content_tags/          # structured-vs-narrative span tags
│
├── results/
│   ├── raw/                   # per-model raw outputs (one file per member)
│   ├── merged/                # the single combined results table
│   ├── tables/                # final results tables for the paper
│   └── figures/               # exported charts
│
├── paper/
│   ├── draft.md               # working paper draft
│   ├── refs.bib               # BibTeX references (verified only)
│   └── figures/               # paper-ready figures
│
└── poster/
    ├── poster_draft.md        # poster content
    └── assets/                # poster images and panels
```
