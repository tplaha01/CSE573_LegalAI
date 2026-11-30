# Current evaluation scorecard

Status: development diagnostics only. The project’s locked test set has not been run. These task-specific results must not be collapsed into one model score.

## 1. Rhetorical-role classification

The source review now covers **117 sentences from 62 cases**; four ambiguous snippets were marked `REVIEW_REQUIRED` and excluded. Labels were written blind to model predictions. The first two rounds (89 sentences) matched heading-derived silver labels 42/89 (47.2%). Round three added 28 source-reviewed sentences selected to enrich issue-framing examples; it has no silver comparison. Sampling is curated and not corpus-representative. Labels are single-reviewed, not adjudicated gold.

Five-fold out-of-fold evaluation used case-grouped folds and scored only the 117 reviewer-labeled sentences. Each scored case was excluded from training. The reviewed-label comparisons train only on reviewed labels from the other development cases. The locked test cases were not used.

| Model / training labels | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| Context cues and attribution, nested scaling/regularization selection (selected) | **68.4%** | **61.4%** | **62.8%** | **67.5%** |
| Context InLegalBERT with rhetorical cues and explicit party attribution | 65.8% | 58.2% | 60.6% | 65.3% |
| Context InLegalBERT with learned rhetorical cues alone | 65.0% | 56.7% | 58.8% | 64.0% |
| Frozen InLegalBERT, previous + target + next sentence | 65.0% | 55.5% | 56.5% | 63.3% |
| TF-IDF context word + character, reviewed labels only | 56.4% | 39.8% | 41.2% | 50.7% |
| TF-IDF context word + character, silver + reviewed labels | 29.9% | 31.8% | 28.9% | 30.2% |
| InLegalBERT target sentence only | 50.4% | 41.2% | 40.3% | 47.9% |

The selected classifier combines learned cues in the three-sentence window with a rule for explicitly attributed party submissions. The classifier artifact and document inference wrapper use this model. Against the previous context encoder, macro-F1 gained 4.1 points on these development folds. A descriptive paired case bootstrap (5,000 resamples) puts the difference between -0.4 and +8.8 points. Argument F1 rose from 0.10 to 0.29, with 3 of 13 argument sentences correctly identified. Issue F1 rose from 0.67 to 0.75. Facts F1 fell from 0.56 to 0.52 and decision F1 from 0.76 to 0.74. The figures in the following historical comparison describe the original context encoder.

On the same reviewed labels and folds, context-window InLegalBERT improved macro-F1 by **15.3 points**, balanced accuracy by **15.7 points**, accuracy by **8.5 points**, and weighted F1 by **12.6 points** over TF-IDF trained on the same reviewed labels. Against sentence-only InLegalBERT, context improved macro-F1 by **16.2 points** and accuracy by **14.5 points**. Adding normalized document/page position did not change scores. Per-class, fold, and prediction details are in `rhetorical_role_inlegalbert_context_cv.json`. Class F1: ARGUMENTS 0.10 (support 13), DECISION 0.76 (20), FACTS 0.56 (19), ISSUE 0.67 (15), REASONING 0.74 (50). ARGUMENTS remains a major failure mode. This is a curated, single-reviewer development evaluation, not production-grade or locked-test evidence.

I trained `models/inlegalbert_context_role_classifier.joblib` on all 117 reviewed development labels. `models/inlegalbert_role_classifier.py` provides a previous/current/next sentence inference wrapper. The artifact uses the local InLegalBERT checkpoint and is not yet wired into the app API. The earlier silver-only comparison and CRF results remain in `rhetorical_role_context_cv.json` and `rhetorical_role_crf_grouped_cv.json`; their labels differ from the reviewed-set target.

The first-round TF-IDF and kNN results are historical. kNN changed macro-F1 from 0.2906 to 0.2921 on the earlier 52-label sample and was not selected. See `docs/ROLE_CLASSIFICATION_RESEARCH_NOTES.md` for the methods and citations.

`JUDGMENT` is not a sentence class: it names the whole opinion. A reasoned conclusion is `REASONING`; the holding, outcome, relief, and final operative directions are `DECISION`. The labeling guide documents this boundary.

The subsequent nested head experiment selected scaling and SVM regularization using three case-grouped folds inside each of the same five outer folds. Macro-F1 reached 62.8%, accuracy 68.4%, and facts F1 0.65. Issue F1 declined from 0.75 to 0.72. Argument F1 remained 0.29. The selected artifact uses the same training-fold selection procedure. Details and per-case predictions are in `rhetorical_role_nested_head.dev.json`. Target-first encoding scored 57.2% macro-F1 and was rejected. The earlier confidence interval above applies to the prior fixed head. These repeated development comparisons remain exploratory.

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

The failure-mode review found that the adapter missed 28/33 gold issues (84.8%) versus 2/33 (6.1%) for base Qwen3-8B. All 12 adapter statements were reviewed as rules or holdings rather than issue formulations. It also hit the token cap in 9/12 generations (75%), ran 17.9x slower, and had 63.9 points lower micro F1. **This fine-tuning run did not improve the base model.** Full breakdown: `issue_lora_failure_mode_analysis.md` and `.json`.

## 3. Precedent retrieval

The chunk BM25 retriever now rewards matching word pairs among the 256 highest-scoring eligible passages. On 16 additional development judgments, queries used the reporter's ACT subject digest and labels used strictly earlier cited judgments present in the chunk index. This measures citation recovery conditional on a usable digest and at least one indexed citation. Macro Recall@5 rose from 79.2% to 85.4%, Recall@10 from 85.4% to 91.7%, and MRR@10 from 0.563 to 0.602. One additional query accounted for the entire Recall@10 gain. Recall@3 fell from 68.8% to 64.6%. Query text, labels and both rankings are in `phrase_retrieval.dev.json`. On the separate three reviewed user-style queries, chunk BM25 kept the same top-five outcomes. The table below records the earlier hybrid baseline.

The updated app uses chunk BM25 for requests of five or fewer results and weighted RRF for deeper retrieval (full-text BM25 weight 2; chunk BM25 and InLegalBERT weight 1 each). Scores use the same three source-citation-reviewed development queries, one precedent label each, single-reviewed. These labels are incomplete citation-silver supervision.

| Metric | App top 5 | App top 10 |
|---|---:|---:|
| Recall | 0.667 | 1.000 |
| Precision | 0.133 | 0.100 |
| MRR | 0.500 | 0.422 |
| nDCG | 0.544 | 0.548 |

The full-text BM25-only baseline scored Recall@10 1.000, MRR@10 0.222, and nDCG@10 0.406. The hybrid improved ranking quality at @10 on these three cases; precision is difficult to interpret because each query has only one known relevant precedent. See `current_hybrid_retrieval_comparison.dev.json`. This remains a small development pilot, not broad evidence of retrieval quality.

Running the final app configuration on the same three reviewed queries reproduced every aggregate in the table. See `phrase_hybrid.dev.json`. A separate equal-weight, rank-sensitive fusion experiment lost one reviewed precedent at ten results, so the original fusion weights were retained.

A subsequent case-support ranking experiment added a bounded bonus for additional matching passages from the same judgment. Citation MRR@10 fell from 0.602 to 0.588 on the 16-case development diagnostic. Recall@10 stayed at 91.7%. The existing phrase ranking remains selected. Results are in `case_support_retrieval.dev.json`.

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

- Gold-standard retrieval Recall@K/MRR/nDCG on a larger, complete reviewed relevance set.
- Double-reviewed claim grounding and six-dimension legal-analysis scores, adjudication, and reviewer agreement.
- Citation coverage, citation identity/validity as a separately reviewed outcome, and a reliable unsupported-claim rate.
- Locked-test results. No test-set examples were used in these development comparisons.
