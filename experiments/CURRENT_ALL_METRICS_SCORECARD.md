# Current evaluation scorecard

Status: development diagnostics only. The project’s locked test set has not been run. These task-specific results must not be collapsed into one model score.

## 1. Rhetorical-role classification

TF-IDF (unigrams/bigrams, 10,000 features) + LinearSVC, trained/tested by case split from `data/processed/split_manifest.json`. Only heading-derived `explicit_heading_silver` labels were scored; `UNKNOWN`/unlabeled sentences were excluded.

| Measure | Score |
|---|---:|
| Accuracy | 13.9% |
| Balanced accuracy | 20.9% |
| Macro precision | 23.3% |
| Macro recall | 20.9% |
| Macro F1 | 13.5% (case-bootstrap 95% CI: 9.0–16.0%) |
| Weighted F1 | 11.8% |

The classifier used 14,319 labeled training sentences and scored 6,907 labeled sentences from 27 of 182 held-out candidate cases; 155 cases had no explicit heading labels. Labels are machine-derived silver, not independently reviewed gold. The confusion matrix and per-class precision/recall/F1 are in `rhetorical_role_tfidf_svm_silver_diagnostic.json`. This score is a weak diagnostic and does not establish that the task labels are usable. CRF was not scored because `python-crfsuite` could not build without MSVC; InLegalBERT is present as a retriever/embedding model, not an evaluated role classifier.

## 2. Issue extraction: base Qwen3-8B vs issue-only LoRA

Development only; 11 scoreable cases, 33 source-reviewed issues, one reviewer. Manual matches give topical credit; the adapter statements generally were rules/holdings rather than issue formulations.

| Measure | Base Qwen3-8B | Fine-tuned LoRA |
|---|---:|---:|
| Micro precision | 79.5% | 41.7% |
| Micro recall | 93.9% | 15.2% |
| Micro F1 | 86.1% (95% CI: 75.4–94.7%) | 22.2% (95% CI: 0–42.1%) |
| Macro case F1 | 83.5% | 15.9% |
| Schema-valid / token-limit hits, 12-case operational run | 12/12 / 0/12 | 3/12 / 9/12 |
| Mean latency | 2.65 s/case | 47.40 s/case |
| Mean generated tokens | 78 | 812 |

Strict issue-form compliance for the adapter was 0/12. Semantic scoring is single-reviewer and provisional. Adapter-minus-base macro case F1 was −67.6 percentage points (paired 95% CI: −90.0 to −40.6 points).

## 3. Precedent retrieval

The app’s v8 answer runs used deterministic dataset BM25, top 5, with identical ordered precedent IDs on all 15 paired responses. The source-citation-reviewed subset contains only 3 development queries, one cited precedent label per query, reviewed once. It is incomplete citation-silver supervision, not complete relevance ground truth.

| Metric | @1 | @3 | @5 |
|---|---:|---:|---:|
| Recall | 0.000 | 0.000 | 0.333 (95% CI: 0–1) |
| Precision | 0.000 | 0.000 | 0.067 (95% CI: 0–0.200) |
| MRR | 0.000 | 0.000 | 0.083 (95% CI: 0–0.250) |
| nDCG | 0.000 | 0.000 | 0.144 (95% CI: 0–0.431) |

These are shared retriever scores, not model-specific retrieval scores. The saved runs returned only five candidates per query, so valid @10 scores are **not available**; the scorer’s @10 output must not be presented as a top-10 result.

## 4. Full-answer generation and grounding: app development run v8

Same 20 development queries, prompt v8, corpus, deterministic BM25 top 5, and decoding configuration. GPT-OSS 120B is the available open-weight model, not a proprietary GPT frontier model.

| Measure | Qwen 27B | GPT-OSS 120B |
|---|---:|---:|
| HTTP responses | 20/20 (100%) | 15/20 (75%) |
| Accepted generated answers | 17/20 (85%; Wilson 95% CI: 64–95%) | 4/20 (20%; Wilson 95% CI: 8–42%) |
| Extractive fallbacks | 3/20 (15%) | 11/20 (55%) |
| Timeouts | 0/20 | 5/20 (25%) |
| Citation anchor/quote-presence check passed | 17/20 | 4/20 |
| Citation metadata validation passed | 20/20 | 15/15 returned responses |
| Precedent lists identical on paired returned cases | 15/15 | 15/15 |
| Query-case retrieved / future-dated cases retrieved | 0 / 0 | 0 / 0 |

On the 20 paired cases, Qwen’s accepted-generation rate was +65 percentage points (case-bootstrap 95% CI: +45 to +85); request-success rate was +25 points (95% CI: +10 to +45).

Single-review claim-support assessment:

| Measure | Qwen 27B | GPT-OSS 120B |
|---|---:|---:|
| Claim ratings | 39 supported, 2 partly supported, 0 unsupported / 41 | 4 supported, 1 partly supported, 0 unsupported / 5 |
| Weighted claim-support score (partly = 0.5) | 0.976 | 0.900 |
| Issue relevance | 13 relevant, 1 partly relevant / 14 answered cases | 2 relevant / 2 answered cases |
| Appropriate abstentions | 3 | 2 |
| Serious errors observed by this reviewer | 0 | 0 |

These are one-reviewer development judgments. Citation quote presence is not entailment; citation identity/validity was not separately double-reviewed; current-law validity, full citation coverage, and inter-reviewer agreement are unscored. GPT-OSS support ratings cover only two substantive answers.

## 5. App issue-helper integration A/B

Same Qwen 27B answer model on 12 dev cases, helper off/on. The adapter supplied suggestions to only 3 helper-on cases; six helper-on provider calls failed with connection errors. The runs were sequential, so the difference is confounded and not causal.

| Measure | Helper off | Helper on |
|---|---:|---:|
| Requests returned | 12/12 | 12/12 |
| Accepted LLM answers | 10/12 (83.3%; Wilson 95% CI: 55.2–95.3%) | 5/12 (41.7%; Wilson 95% CI: 19.3–68.0%) |
| Extractive fallbacks | 2/12 | 7/12 |
| Anchor checks passed | 10/12 | 5/12 |
| Citation metadata validation | 12/12 | 12/12 |
| Identical paired retrieval lists | — | 9/12 |

Paired accepted-generation difference favored helper-off by 41.7 points (95% CI: +16.7 to +66.7). A single reviewer rated helper-off cited excerpts: 1 supported, 2 partly supported, 2 unsupported; weighted excerpt-support score 0.40. No claim bullets were available to review for helper-on.

## 6. Older adapter silver diagnostic and training loss

- Separate 73-case adapter run against TA silver references: 30/73 schema-valid; 43/73 hit the token limit. Normalized exact-match precision/recall/F1 were each 0.0. This is a string-match diagnostic, not semantic issue accuracy; no paired base run exists.
- Sol training job 2671911 completed 306/306 steps at 2 epochs. Held-out evaluation loss was 1.6728. Loss is a training diagnostic, not legal-task accuracy or evidence of improvement over base Qwen.

## Not yet scored

- CRF and InLegalBERT rhetorical-role classification on reviewed labels.
- Gold-standard retrieval Recall@K/MRR/nDCG on a larger, complete reviewed relevance set; top-10 retrieval.
- Double-reviewed claim grounding and six-dimension legal-analysis scores, adjudication, and reviewer agreement.
- Citation coverage, citation identity/validity as a separately reviewed outcome, and a reliable unsupported-claim rate.
- Locked-test results. No test-set examples were used in these development comparisons.
