# Results

Everything here is regenerated from the CSVs in `results/tables/` and `data/legibility_audit/` by `scripts/evaluation/rq1_rq4_model_tests.py`, `rq2_legibility.py` and `rq3_scoring_and_figures.py`.
Corpus: 61 scored records (AMR_059 excluded), 7 models. The four frontier models have 3 runs per record, the three open-source models 1 run.

## RQ1: whole-record accuracy

Medians are taken over the runs for each record, then across records.
Claude Sonnet has 60 records, the other models 61.

| Model | Raw CER | Normalised CER | Raw WER | Normalised WER |
| :-- | :-: | :-: | :-: | :-: |
| GPT-5 | 0.280 | 0.104 | 0.482 | 0.392 |
| Claude Opus | 0.279 | 0.117 | 0.556 | 0.422 |
| Claude Sonnet | 0.282 | 0.153 | 0.554 | 0.353 |
| Qwen3-VL | 0.308 | 0.164 | 0.592 | 0.410 |
| GPT-4o | 0.299 | 0.166 | 0.451 | 0.316 |
| OlmoOCR | 0.294 | 0.238 | 0.586 | 0.435 |
| PaddleOCR-VL | 0.534 | 0.366 | 0.788 | 0.658 |

Friedman test across the seven models on the 60 records they share: chi-squared = 136.3, p = 6.0e-27 (`results/tables/rq1_model_test.csv`).

![Median normalised CER by model](../results/figures/group_comparison_cer.png)

## RQ2: legibility

Each record was rated for legibility on the four-point scale of Rodriguez-Vera et al. (2002) by medically trained raters. The ratings of two raters are used here (`data/legibility_audit/ratings.csv`, 61 records).
Weighted kappa between the two raters is 0.378 (exact agreement 57.4%). The tier of a record is the less legible of its two ratings.
Record CER is the mean normalised CER over the seven models, on the 60 records all models share.

| Legibility tier | Records | Median CER | Mean CER |
| :-- | :-: | :-: | :-: |
| Clearly legible | 11 | 0.335 | 0.506 |
| Mostly legible | 29 | 0.185 | 0.497 |
| Mostly illegible | 15 | 0.343 | 0.674 |
| Illegible | 5 | 0.257 | 0.419 |

Kruskal-Wallis across the four tiers: H = 2.10, p = 0.553. CER does not differ significantly between tiers, and it does not rise steadily from the clearest to the least legible tier.

![Record CER by legibility tier](../results/figures/rq2_cer_by_legibility.png)

## RQ3: content type

Scoring rules: DRUG_NAME and NARRATIVE use CER. DATE, DOSE and VITALS_VALUE use exact match with no partial credit
(50 mg is not 500 mg). A span is correct when its text, ignoring case and whitespace, occurs in the model output with digit
boundaries, as many times as it occurs in the ground truth for that record. Vitals spans include the unit, so "82 bpm" read as "82" is an error.
Tagged spans per run: 589 (NARRATIVE 277, DATE 145, DRUG_NAME 93, DOSE 44, VITALS_VALUE 30). Across all models and runs, 8,832 spans are scored.

Pooled span error rate (exact-match error for DATE, DOSE, VITALS_VALUE; mean CER for DRUG_NAME, NARRATIVE):

| Model | DATE | DOSE | VITALS | DRUG_NAME | NARRATIVE |
| :-- | :-: | :-: | :-: | :-: | :-: |
| GPT-5 | 0.214 | 0.000 | 0.133 | 0.095 | 0.313 |
| Claude Opus | 0.317 | 0.015 | 0.056 | 0.091 | 0.318 |
| Claude Sonnet | 0.186 | 0.000 | 0.122 | 0.081 | 0.327 |
| Qwen3-VL | 0.359 | 0.114 | 0.400 | 0.161 | 0.409 |
| GPT-4o | 0.246 | 0.068 | 0.311 | 0.073 | 0.298 |
| OlmoOCR | 0.214 | 0.159 | 0.233 | 0.160 | 0.334 |
| PaddleOCR-VL | 0.600 | 0.386 | 0.367 | 0.416 | 0.568 |

Paired Wilcoxon tests per model and category against narrative CER (records with both span types, Holm-corrected over 28 tests) are in
`results/tables/rq3_test_results.csv`. What they show:

* Drug names and doses are transcribed significantly better than narrative text by GPT-5, Claude Opus, Claude Sonnet and GPT-4o.
* Dates are not significantly different from narrative for any model.
* Vitals values differ from narrative for Claude Opus only after correction.
* PaddleOCR-VL shows no category advantage.
* Paired sample sizes per category range from 14 to 37 records.

### Drug names vs narrative

The narrative dot is the median narrative CER on the 29 records that contain drug-name spans, so both dots use the same records.

![Drug names vs narrative](../results/figures/rq3_drug_vs_narrative.png)

## RQ4: frontier vs open-source models

Per record, the mean normalised CER of the four frontier models (GPT-5, GPT-4o, Claude Opus, Claude Sonnet) is compared with that of the three open-source models (Qwen3-VL, OlmoOCR, PaddleOCR-VL), on the 60 shared records.

| Group | Median CER | Mean CER |
| :-- | :-: | :-: |
| Frontier | 0.164 | 0.199 |
| Open-source | 0.385 | 0.987 |

Paired Wilcoxon test over records: p = 1.3e-10 (`results/tables/rq4_frontier_vs_open_source.csv`).

![Frontier vs open-source](../results/figures/rq4_frontier_vs_open_source.png)

## RQ5: comparison with published precedent

The closest published benchmark is Pather et al. (2026), which tests 17 models on 49 redacted patient-held maternity case records from South African antenatal clinics.
Models extract named fields from the printed form into a JSON template, with normalisation rules in the prompt. Free-text fields are scored separately with CER and WER, reported as medians over forms.

| Model family | Pather et al. model | Pather et al. CER | Pather et al. WER | AMR model | AMR CER | AMR WER |
| :-- | :-- | :-: | :-: | :-- | :-: | :-: |
| GPT | GPT 5.4 | 0.43 | 0.56 | GPT-5 (`gpt-5.4`) | 0.104 | 0.392 |
| Claude Sonnet | Sonnet 4.6 | 0.37 | 0.56 | Claude Sonnet (`claude-sonnet-5`) | 0.153 | 0.353 |
| Claude Opus | Opus 4.6 | 0.54 | 0.72 | Claude Opus (`claude-opus-4-8`) | 0.117 | 0.422 |

The best free-text result in Pather et al. is Gemini 3.1 Pro (CER 0.31, WER 0.50). Gemini is not among the AMR results above. AMR values are whole-record medians of normalised CER and WER (RQ1 table).
On AMR narrative spans only, the pooled CER for the four frontier models is 0.298 to 0.327 (RQ3 table).

What is and is not comparable:

* The tasks differ: structured field extraction from a printed form, against plain-text transcription of free-form prose.
* The metric scope differs: free-text fields only, against whole records or narrative spans.
* The Claude versions differ (Sonnet 4.6 and Opus 4.6 against `claude-sonnet-5` and `claude-opus-4-8`). GPT 5.4 is the same model in both.
* Open-source models scored lowest in both studies, as in RQ4.

## References

* Pather N, Fouché J, Mundia S, Technau K-G, Malaba T, Welte A, Mehta U, Bassett BA. From Handwriting to Structured Data: Benchmarking AI Digitisation of Handwritten Forms. arXiv:2604.16504, 2026.
* Rodríguez-Vera FJ, Marín Y, Sánchez A, Borrachero C, Pujol E. Illegible handwriting in medical records. J R Soc Med 2002;95(11):545-546.

## Scoring notes

* Spans are located in the model output by a best-match window (`rq3_span_alignment.py`), and DRUG_NAME and NARRATIVE CER depend on that alignment.
* Exact match counts repeated values: a date written 3 times in the ground truth must appear 3 times in the output.
  A model that writes ditto marks or omits repeated rows is penalised.
* Dates are scored on the written form. "29|12|23" for "29/12/23" is an error.

## Data and record sets

* **Data.** Tables are computed from `scores_per_run.csv`, `model_outputs.csv` and `data/legibility_audit/ratings.csv`.
* **Runs.** GPT-5, GPT-4o, Claude Opus and Claude Sonnet: three runs per record, collapsed to the per-record median. Qwen3-VL, OlmoOCR and PaddleOCR-VL: one run per record.
* **Settings.** One shared prompt for every model, temperature 0 for the API models and greedy decoding for the open-source models. Claude and the open-source models stop at 2,048 new tokens; GPT has no output limit. Longest frontier output is about 1,000 tokens, so the limit never cuts a transcription short. No reasoning or thinking mode was switched on for any model; reasoning settings were left at the API defaults. Pages are sent as full images; for Claude, an image whose longest side exceeds 4,000 pixels is scaled down to 4,000 (this affects AMR_021 and the later pages of AMR_002). Records that span several pages are transcribed page by page and joined with a line break.
* **Record sets.** The RQ1 table uses all records each model has. The Friedman test, RQ2 and the frontier vs open-source comparison use the 60 records that all seven models share.
