# Results

Seven models read 60 handwritten Nigerian clinical records, zero-shot. Frontier models transcribe far better than open-source models, no model is clinically reliable on dates, and handwriting legibility did not predict error.

| Question | Finding | Status |
| :-- | :-- | :-: |
| RQ1. Which model reads best? | GPT-5 and Claude Opus lead and are statistically tied. PaddleOCR-VL is the weakest. | Answered |
| RQ2. Does legibility predict error? | No clear relationship between rated legibility and error. | Inconclusive |
| RQ3. Which content is hardest? | Doses and drug names are read best; dates and vitals values keep the most errors. | Answered |
| RQ4. Frontier or open-source? | Frontier models have less than half the error of open-source models. | Answered |
| RQ5. How does this compare with the South African benchmark? | Error rates here are lower for all three shared model families. | Descriptive only |

Everything below is regenerated from the CSVs in `results/tables/` and `data/legibility_audit/` by the scripts in `scripts/evaluation/`. Scoring rules and record sets are at the end of the page.

## RQ1. GPT-5 and Claude Opus read best

![Median normalised CER by model](../results/figures/group_comparison_cer.png)

| Model | Raw CER | Normalised CER | Raw WER | Normalised WER |
| :-- | :-: | :-: | :-: | :-: |
| GPT-5 | 0.284 | 0.127 | 0.487 | 0.394 |
| Claude Opus | 0.282 | 0.129 | 0.559 | 0.437 |
| Claude Sonnet | 0.282 | 0.153 | 0.554 | 0.353 |
| GPT-4o | 0.303 | 0.166 | 0.456 | 0.325 |
| Qwen3-VL | 0.312 | 0.171 | 0.604 | 0.414 |
| OlmoOCR | 0.298 | 0.249 | 0.591 | 0.441 |
| PaddleOCR-VL | 0.536 | 0.369 | 0.790 | 0.675 |

* The models differ significantly (Friedman test over the 60 records, chi-squared = 136.3, p = 6.0e-27).
* GPT-5 and Claude Opus are not significantly different from each other (paired Wilcoxon, p = 0.13).
* PaddleOCR-VL has a median CER of 0.369 but a mean of 2.34. A few records fail almost completely, so the median is the fair summary.
* No model is below 0.12 normalised CER, so none is reliable for unchecked transcription.

## RQ2. Legibility does not clearly predict error

![Record CER by legibility tier](../results/figures/rq2_cer_by_legibility.png)

| Legibility tier | Records | Median CER | Mean CER |
| :-- | :-: | :-: | :-: |
| Clearly legible | 11 | 0.335 | 0.506 |
| Mostly legible | 29 | 0.185 | 0.497 |
| Mostly illegible | 15 | 0.343 | 0.674 |
| Illegible | 5 | 0.257 | 0.419 |

* CER does not differ significantly between tiers (Kruskal-Wallis, H = 2.10, p = 0.553) and does not rise steadily from the clearest to the least legible tier.
* Two raters agreed only fairly (weighted kappa 0.364, exact agreement 56.7%), and the tiers hold 5 to 29 records each.
* The data cannot show an effect of legibility. It does not show that there is none.

## RQ3. Doses and drug names are read best; dates and vitals values keep the most errors

![Exact-match accuracy on dates, doses and vitals values](../results/figures/rq3_critical_values.png)

Dates, doses and vitals values are scored by exact match with no partial credit (50 mg is not 500 mg).

| Model | Dates | Doses | Vitals values |
| :-- | :-: | :-: | :-: |
| Claude Sonnet | 0.814 | 1.000 | 0.878 |
| GPT-5 | 0.786 | 1.000 | 0.867 |
| Claude Opus | 0.683 | 0.985 | 0.944 |
| OlmoOCR | 0.786 | 0.841 | 0.767 |
| GPT-4o | 0.754 | 0.932 | 0.689 |
| Qwen3-VL | 0.641 | 0.886 | 0.600 |
| PaddleOCR-VL | 0.400 | 0.614 | 0.633 |

* Claude Sonnet and GPT-5 read every dose correctly. No model gets more than 82% of dates right.
* PaddleOCR-VL gets 40% of dates right.

![Drug names vs narrative](../results/figures/rq3_drug_vs_narrative.png)

Drug names are scored with CER. The narrative dot is the median narrative CER on the 29 records that contain drug names, so both dots use the same records.

* Drug names are transcribed significantly better than narrative text by GPT-5, Claude Opus, Claude Sonnet, GPT-4o and Qwen3-VL (paired Wilcoxon, Holm-corrected over 28 tests).
* Doses are significantly better than narrative for GPT-5, Claude Opus, Claude Sonnet and GPT-4o.
* Dates do not differ significantly from narrative for any model. PaddleOCR-VL shows no category advantage.
* Paired sample sizes per category range from 14 to 37 records. Full tests are in `results/tables/rq3_test_results.csv`.

Pooled span error rate (exact-match error for dates, doses and vitals; mean CER for drug names and narrative):

| Model | Dates | Doses | Vitals | Drug names | Narrative |
| :-- | :-: | :-: | :-: | :-: | :-: |
| GPT-5 | 0.214 | 0.000 | 0.133 | 0.095 | 0.313 |
| Claude Opus | 0.317 | 0.015 | 0.056 | 0.091 | 0.317 |
| Claude Sonnet | 0.186 | 0.000 | 0.122 | 0.081 | 0.327 |
| Qwen3-VL | 0.359 | 0.114 | 0.400 | 0.161 | 0.410 |
| GPT-4o | 0.246 | 0.068 | 0.311 | 0.073 | 0.298 |
| OlmoOCR | 0.214 | 0.159 | 0.233 | 0.160 | 0.335 |
| PaddleOCR-VL | 0.600 | 0.386 | 0.367 | 0.416 | 0.569 |

## RQ4. Frontier models clearly outperform open-source models

![Frontier vs open-source](../results/figures/rq4_frontier_vs_open_source.png)

| Group | Median CER | Mean CER |
| :-- | :-: | :-: |
| Frontier (GPT-5, GPT-4o, Claude Opus, Claude Sonnet) | 0.164 | 0.199 |
| Open-source (Qwen3-VL, OlmoOCR, PaddleOCR-VL) | 0.385 | 0.987 |

* Per record, the mean normalised CER of the four frontier models is compared with that of the three open-source models. The paired Wilcoxon test gives p = 1.3e-10.
* The median gap is about 2.3 times. The mean gap is larger because of PaddleOCR-VL's failures.
* Qwen3-VL alone is competitive with GPT-4o (0.171 against 0.166).

## RQ5. Error rates here are lower than in the South African benchmark

![This benchmark compared with Pather et al.](../results/figures/rq5_precedent.png)

The closest published benchmark is Pather et al. (2026): 17 models on 49 patient-held maternity case records from South African antenatal clinics. Models extract named fields from the printed form into a JSON template, and free-text fields are scored with CER and WER, reported as medians over forms.

| Model family | Pather et al. model | Pather et al. CER | Pather et al. WER | Model in this study | CER | WER |
| :-- | :-- | :-: | :-: | :-- | :-: | :-: |
| GPT | GPT 5.4 | 0.43 | 0.56 | GPT-5 (`gpt-5.4`) | 0.127 | 0.394 |
| Claude Sonnet | Sonnet 4.6 | 0.37 | 0.56 | Claude Sonnet (`claude-sonnet-5`) | 0.153 | 0.353 |
| Claude Opus | Opus 4.6 | 0.54 | 0.72 | Claude Opus (`claude-opus-4-8`) | 0.129 | 0.437 |

* This comparison is descriptive. Pather et al. report no per-form data, so no test is possible.
* The tasks differ: structured field extraction from a printed form, against plain-text transcription of free-form prose.
* The metric scope differs: free-text fields only, against whole records.
* The Claude versions differ (Sonnet 4.6 and Opus 4.6 against `claude-sonnet-5` and `claude-opus-4-8`). GPT 5.4 is the same model in both.
* Open-source models scored lowest in both studies, as in RQ4. The best free-text result in Pather et al. is Gemini 3.1 Pro (CER 0.31, WER 0.50); Gemini is not among the models in this study.

## Methods and scoring

* **Models and runs.** GPT-5, GPT-4o, Claude Opus and Claude Sonnet: three runs per record, collapsed to the per-record median. Qwen3-VL, OlmoOCR and PaddleOCR-VL: one run per record.
* **Settings.** One shared prompt for every model, temperature 0 for the API models and greedy decoding for the open-source models. Claude and the open-source models stop at 2,048 new tokens; GPT has no output limit. The longest frontier output is about 1,000 tokens, so the limit never cuts a transcription short. No reasoning or thinking mode was switched on for any model. Pages are sent as full images; for Claude, an image whose longest side exceeds 4,000 pixels is scaled down to 4,000 (this affects AMR_021). Records that span several pages are transcribed page by page and joined with a line break.
* **CER and WER.** Raw scores compare the output with the ground truth as written. Normalised scores only unify encoding and collapse whitespace and line breaks; case and punctuation are left alone because both can matter clinically (Mg against mg, "BP 110/70" against "BP 110-70").
* **RQ1 and RQ4 aggregation.** Median over the runs for each record, then median across records. RQ4 averages the models in each group per record before the paired test.
* **RQ2 ratings.** Each record was rated for legibility on the four-point scale of Rodriguez-Vera et al. (2002) by medically trained raters. Two raters' ratings are used (`data/legibility_audit/ratings.csv`). The tier of a record is the less legible of its two ratings, and record CER is the mean normalised CER over the seven models.
* **RQ3 spans.** Tagged spans per run: 588 (narrative 276, dates 145, drug names 93, doses 44, vitals values 30), 8,820 scored spans in all. A date, dose or vitals span is correct when its text, ignoring case and whitespace, occurs in the model output with digit boundaries, as many times as it occurs in the ground truth for that record. Vitals spans include the unit, so "82 bpm" read as "82" is an error. Repeated values must be repeated: a date written three times in the ground truth must appear three times in the output. Dates are scored on the written form, so "29|12|23" for "29/12/23" is an error. Spans are located in the model output by a best-match window (`rq3_span_alignment.py`), and drug-name and narrative CER depend on that alignment.
* **Record sets.** The corpus has 62 records. AMR_059 is left out because it has no valid typed transcript, and AMR_002 because Claude Sonnet has no output for its later pages, which keeps all seven models on the same 60 records. Every table and test on this page uses those 60.

## References

* Pather N, Fouché J, Mundia S, Technau K-G, Malaba T, Welte A, Mehta U, Bassett BA. From Handwriting to Structured Data: Benchmarking AI Digitisation of Handwritten Forms. arXiv:2604.16504, 2026.
* Rodríguez-Vera FJ, Marín Y, Sánchez A, Borrachero C, Pujol E. Illegible handwriting in medical records. J R Soc Med 2002;95(11):545-546.
