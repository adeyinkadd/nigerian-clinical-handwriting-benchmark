# AMR: Nigerian Handwritten Clinical Records Benchmark

An open benchmark for evaluating how accurately current AI vision-language models recognise **Nigerian handwritten clinical records** (ward round notes, vitals charts, discharge summaries). Built o[...]

This repository contains the evaluation code, configuration, and results that accompany the paper. Everything is designed so anyone can reproduce every number we report.

---

## What this benchmark does

- Sends each handwritten record image to a set of AI models (frontier and open-source) under **zero-shot** conditions (no task-specific training).
- Measures transcription accuracy with **Character Error Rate (CER)** and **Word Error Rate (WER)** against author-provided ground-truth transcriptions.
- Reports results **stratified two ways**: by record legibility (clear / ambiguous / flagged) and by content type (structured content vs. free-text narrative).

---

## Repository structure

```
amr-benchmark/
├── config/          # shared settings, the exact prompt, model list
├── src/             # reusable code (inference, evaluation, stats)
├── notebooks/       # numbered notebooks that run the pipeline, in order
├── data/            # samples, legibility audit output, content tags
├── results/         # raw outputs -> merged -> final tables & figures
├── paper/           # paper draft and references
└── poster/          # poster content and assets
```

See `STRUCTURE.md` for the full annotated tree.

---

## Quick start

1. **Clone the repo**
   ```bash
   git clone https://github.com/adeyinkadd/nigerian-clinical-handwriting-benchmark.git
   cd nigerian-clinical-handwriting-benchmark
   ```
2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
3. **Add your API keys**
   ```bash
   cp .env.example .env
   # then open .env and paste in your keys
   ```
4. **Run the setup check** (proves it works on one record before scaling)
   ```bash
   jupyter notebook notebooks/00_setup_check.ipynb
   ```
5. **Run the evaluation** — open the run notebooks in order (01, 02), then merge (03), then produce tables and figures (04, 05).

---

## How to reproduce our results

| Step | Notebook | What it does |
|------|----------|--------------|
| 0 | `00_setup_check.ipynb` | Verify API access + one-record smoke test |
| 1 | `01_run_frontier.ipynb` | Run the proprietary models |
| 2 | `02_run_opensource.ipynb` | Run the open-source models |
| 3 | `03_merge_and_stratify.ipynb` | Merge and score results (legibility and content tags to be joined once audit files are added) |
| 4 | `04_stats_and_tables.ipynb` | Statistical tests, results tables, hypothesis verdicts (not yet added) |
| 5 | `05_figures.ipynb` | Charts for the paper and poster (not yet added) |

Every run uses the fixed settings in `config/` — the same prompt, the same normalisation, the same run count — so results are comparable across models and machines.

---

## The corpus

The AMR corpus is hosted on Hugging Face (CC-BY 4.0). Each record is a **real** handwritten clinical document by a Nigerian medical student, intern, or doctor, describing a **fictional** clinical scenario.

Hugging Face dataset:

- https://huggingface.co/datasets/Nigeria-Health-data-OCR-pipeline/African-Medical-Records

To load the dataset in Python using the datasets library:

```python
# install if needed: pip install datasets
from datasets import load_dataset

# dataset id on Hugging Face
ds = load_dataset("Nigeria-Health-data-OCR-pipeline/African-Medical-Records")
print(ds)
```

Or using the huggingface_hub to snapshot-download the dataset files:

```python
# install if needed: pip install huggingface-hub
from huggingface_hub import snapshot_download

# dataset repo id
repo_id = "Nigeria-Health-data-OCR-pipeline/African-Medical-Records"
# downloads files into ./data by default (or specify local_dir)
path = snapshot_download(repo_id=repo_id, repo_type='dataset', local_dir='data')
print("Downloaded dataset to:", path)
```

If you want a small quick test without downloading the full dataset, consider adding a `data/sample/` folder with a few records (kept small) for CI and smoke tests.

---

## License

Code: MIT (see `LICENSE`). Corpus: CC-BY 4.0 (on Hugging Face).

## Citation

If you use this benchmark, please cite the paper (see `CITATION.cff`).

## Contributors

Built by the AMR team through the Internal Medicine Interest Group of Nigeria (IMGN), with benchmarking in collaboration with the ML collective Africa Medical Imaging Focus group.

## Results

Corrected tables and charts are in `results/` and summarised in [docs/RESULTS.md](docs/RESULTS.md). Regenerate them with `python scripts/evaluation/rq3_rescore_and_figures.py`.
