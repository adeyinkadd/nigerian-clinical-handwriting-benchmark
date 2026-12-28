# Nigerian Handwritten Clinical Records Benchmark

An open benchmark for evaluating how accurately current AI vision-language models recognise **Nigerian handwritten clinical records** (ward round notes, vitals charts, discharge summaries). Built on the African Medical Records dataset; results cover 60 records.

This repository contains the evaluation code, configuration, and results that accompany the study. Everything is designed so anyone can reproduce every number we report.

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

The corpus is hosted on Hugging Face (CC-BY 4.0). Each record is **real** handwriting by a Nigerian medical student, intern, or doctor on a clinical document describing a **fictional** patient.

Hugging Face dataset:

- https://huggingface.co/datasets/Nigeria-Health-data-OCR-pipeline/African-Medical-Records

The results in this repository use version 1.0 of the dataset (commit `fa27d29`). The current release is version 1.2 ([DOI 10.57967/hf/12788](https://doi.org/10.57967/hf/12788)).

To download the dataset files in Python:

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

## Who uses it

As of December 2026, the dataset behind this benchmark has more than 6,800 downloads on Hugging Face. Public work that uses or cites it includes:

- [John Snow Labs](https://github.com/JohnSnowLabs/visual-nlp-workshop/tree/master/jupyter/prescriptions/nigeria): includes five of its images in `visual-nlp-workshop`.
- [unth-theatre](https://github.com/astrobsm/unth-theatre): compares OCR engines on it.
- [chartlock-reader](https://github.com/DrAhmed7887/chartlock-reader): evaluates a handwriting reader on it.
- [scribe](https://github.com/kod201/scribe): uses 20 pairs from it to test a clinical form reader.
- [OCR-noise-exchangeability](https://github.com/Barath-1B/OCR-noise-exchangeability): uses it in a study of OCR noise.
- [ClinOCR-Bench](https://arxiv.org/abs/2607.03650): cites it among public medical OCR datasets.

---

## License

Code: MIT (see `LICENSE`). Corpus: CC-BY 4.0 (on Hugging Face).

## Citation

If you use this benchmark, please cite this repository (see `CITATION.cff`).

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
| RQ5. Comparison with the South African benchmark | Error rates here are lower for all three shared model families. | Descriptive only |

Regenerate the tables and figures with the four scripts in `scripts/evaluation/` named above.
