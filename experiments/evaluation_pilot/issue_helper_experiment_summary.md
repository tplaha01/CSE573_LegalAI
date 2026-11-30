# Qwen3-8B issue helper pilot

## Design

- Development only: 12 cases; locked test untouched.
- Issue extraction: same Qwen3-8B revision, prompt, deterministic decoding, 1,024-token cap, and input file for base and LoRA runs.
- App comparison: same Qwen 27B app, prompt v8, hybrid retrieval, corpus hash `198859c175ce62f085f70477696f0fec2b657d81ed4a5be48e9f58cd23b92d9e`, and 12 cases. The adapter produced suggestions for only 3 cases; 9 helper-on rows therefore had no suggested issues.

## Issue extractor: base versus LoRA

| Measure | Base Qwen3-8B | Issue-only LoRA |
|---|---:|---:|
| Schema-valid output | 12/12 (100%) | 3/12 (25%) |
| Token-limit hit | 0/12 (0%) | 9/12 (75%) |
| Mean latency per case | 2.65 s | 47.40 s |
| Mean generated tokens | 78 | 812 |
| Mean issue strings in valid outputs | 3.33 | 4.00 |
| Unique normalized issue strings among valid outputs | 40/40 (100%) | 11/12 (91.7%) |

Paired adapter-minus-base schema-valid rate was **-75 percentage points** (case-bootstrap 95% CI: -100 to -50 points). Adapter-minus-base latency was **+44.75 seconds per case** (95% CI: +31.90 to +56.74). These are generation-format and runtime measures, not issue correctness. The earlier 73-case silver exact-match diagnostic is separate and not a semantic score.

### Provisional source-label semantic score

I then wrote source-based issue labels from the development party arguments and matched predictions one-to-one. Eleven cases were scoreable; `fresh-1966631` was excluded because its extracted argument contains only a statutory explanation and does not reliably state the litigated issue. This is a **single-reviewer provisional annotation**, not the planned independent two-reviewer adjudication.

| Measure | Base Qwen3-8B | Fine-tuned adapter |
|---|---:|---:|
| Micro precision | 79.5% | 41.7% |
| Micro recall | 93.9% | 15.2% |
| Micro F1 | 86.1% (case-bootstrap 95% CI 75.4–94.7%) | 22.2% (95% CI 0.0–42.1%) |
| Macro case F1 | 83.5% | 15.9% |

Adapter-minus-base macro case F1 was **-67.6 percentage points** (paired case-bootstrap 95% CI: -90.0 to -40.6). Manual one-to-one matches credit topical overlap even when an adapter output states a legal rule or outcome instead of an issue. The adapter produced **0/12 issue-form statements** among its schema-valid predictions; its outputs largely stated legal conclusions and repeated them. This task-format failure makes the adapter unsuitable as an issue-extraction helper in this run. Scores need a second independent source annotator and adjudication before being treated as final.

## App: issue helper off versus on

| Measure | Helper off | Helper on |
|---|---:|---:|
| App requests returned | 12/12 | 12/12 |
| Accepted LLM answer | 10/12 (83.3%; Wilson 95% CI 55.2–95.3%) | 5/12 (41.7%; Wilson 95% CI 19.3–68.0%) |
| Extractive fallbacks | 2/12 | 7/12 |
| Claim-anchor validation passed | 10/12 | 5/12 |
| Citation metadata validation passed | 12/12 | 12/12 |
| Retrieved precedents | 60 | 60 |
| Identical ordered retrieval lists across paired cases | — | 9/12 (75%) |
| Query-case retrievals / later-than-query decisions | 0 / 0 | 0 / 0 |

The paired accepted-generation difference was **+41.7 percentage points for helper off** (95% bootstrap CI: +16.7 to +66.7). The helper-on run also had **6 model-provider connection errors** and one quote-anchor validation failure; helper-off had two quote-anchor failures. The runs were sequential, not interleaved, and provider errors clustered in the second run. This pilot therefore does **not** establish that issue suggestions caused the lower helper-on acceptance rate. Only 3 cases actually received adapter suggestions, so the effective treatment sample is too small for a reliable quality conclusion.

Single-reviewer, cited-excerpt assessment of the five helper-off claims: **1 supported, 2 partly supported, 2 unsupported by the cited excerpt**; weighted excerpt-support score **0.40**. This is not full-judgment or current-law review and has no independent second reviewer. The helper-on run had no displayed claim bullets to rate. No legal-accuracy conclusion or statistical quality comparison is available.

## Appraisal

On this pilot, the LoRA is not ready to supply issues to the app: three quarters of its outputs were cut off, compared with no truncations for base Qwen3-8B. Do not automatically use its suggestions or treat the app helper A/B as evidence of improved research quality. Retrieval Recall@k remains unavailable because the separate 20-case retrieval set has no source-reviewed relevance annotations; issue-extraction F1 does not measure retrieval. The 40-case locked test remains untouched.

Machine-readable results: `issue_base_vs_adapter_generation_scores.json`, `issue_gold_annotations.dev_single_review.jsonl`, `issue_output_matches.dev_single_review.jsonl`, `issue_semantic_scores.dev_single_review.json`, `dev_issue_helper_ab_operational_comparison.json`, and `dev_issue_helper_ab_single_reviewer.json`.
