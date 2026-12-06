# AMR: Nigerian Handwritten Clinical Records Benchmark

An open benchmark for evaluating how accurately current AI vision-language models recognise **Nigerian handwritten clinical records** (ward round notes, vitals charts, discharge summaries). Built o[...]

This repository contains the evaluation code, configuration, and results that accompany the paper. Everything is designed so anyone can reproduce every number we report.

---

## What this benchmark does

- Sends each handwritten record image to a set of AI models (frontier and open-source) under **zero-shot** conditions (no task-specific training).
- Measures transcription accuracy with **Character Error Rate (CER)** and **Word Error Rate (WER)** against author-provided ground-truth transcriptions.
- Reports results **stratified two ways**: by record legibility (a four-point scale from clearly legible to illegible) and by content type (structured content vs. free-text narrative).

---

## Repository structure

```
nigerian-clinical-handwriting-benchmark/
├── config/          # shared settings, the exact prompt, model list
├── src/             # reusable code (corpus, inference, providers, evaluation, normalisation)
├── notebooks/       # numbered notebooks that run the pipeline, in order
├── scripts/         # dataset download and evaluation scripts
├── data/            # annotated ground truth (content-type tags)
├── results/         # tables and figures
└── docs/            # results summary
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
5. **Run the evaluation** — open the run notebooks in order (01, 02), then merge and score (03), then regenerate the tables and figures with `rq3_scoring_and_figures.py`, `rq2_legibility.py` and `rq1_rq4_model_tests.py` in `scripts/evaluation/`.

---

## How to reproduce our results

| Step | Notebook or script | What it does |
|------|----------|--------------|
| 0 | `00_setup_check.ipynb` | Verify API access + one-record smoke test |
| 1 | `01_run_frontier.ipynb` | Run the proprietary models |
| 2 | `02_run_opensource.ipynb` | Run the open-source models |
| 3 | `03_merge_and_stratify.ipynb` | Merge and score results |
| 4 | `scripts/evaluation/rq3_scoring_and_figures.py`, `rq2_legibility.py`, `rq1_rq4_model_tests.py`, `rq5_precedent.py` | Results tables and figures |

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

---

## License

Code: MIT (see `LICENSE`). Corpus: CC-BY 4.0 (on Hugging Face).

## Citation

If you use this benchmark, please cite the paper (see `CITATION.cff`).

## Contributors

Created by David Adeyinka, with Victor Ogundele and the MLC Africa: Medical Imaging Focus Group (ML Collective), through the Internal Medicine Interest Group of Nigeria (IMGN).

## Results

Seven models read 60 handwritten Nigerian clinical records, zero-shot. Full results, figures and methods are in [docs/RESULTS.md](docs/RESULTS.md); tables are in `results/tables/`.

| Question | Finding | Status |
| :-- | :-- | :-: |
| RQ1. Which model reads best? | GPT-5 (median CER 0.127) and Claude Opus (0.129) lead and are statistically tied. | Answered |
| RQ2. Does legibility predict error? | No clear relationship between rated legibility and error. | Inconclusive |
| RQ3. Which content is hardest? | Doses and drug names are read best; dates and vitals values keep the most errors. | Answered |
| RQ4. Frontier or open-source? | Frontier models have less than half the error of open-source models (median CER 0.164 against 0.385). | Answered |
| RQ5. Comparison with the South African benchmark | AMR error rates are lower for all three shared model families. | Descriptive only |

Regenerate the tables and figures with the four scripts in `scripts/evaluation/` named above.
