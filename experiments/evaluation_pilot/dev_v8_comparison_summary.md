# Development comparison: Qwen and GPT-OSS (prompt v8)

## Setup

- Split: the same 20 development queries; no locked-test queries were sent.
- Query SHA-256: `6c29fe73a602dc54fea5562da65472244947648e77a32bbabdb681448f347738`.
- Prompt: `grounded-case-comparison-json-v8`; token cap 2,400; temperature 0; Qwen thinking disabled.
- Corpus: 242,445 passages, SHA-256 `066c5531b3bb18baf1e868c736d18ca66f9b1d739c4d3ce7062fbb7ac4c5d62d`.
- Retrieval: deterministic BM25, top 5, one passage per case, graph disabled.
- Systems: app model `qwen38-27b` and the available open-weight `gpt-oss-120b`. GPT-OSS is not a proprietary GPT frontier model.
- Both run artifacts record the same prompt, query hash, and corpus hash. All 15 queries for which both systems returned a response had identical ordered precedent IDs. Neither system retrieved the query judgment itself or a decision later than the query date (Qwen: 100 dated precedent decisions; GPT-OSS: 75).

## Operational results

| Measure | Qwen 27B | GPT-OSS 120B |
| --- | ---: | ---: |
| Development cases | 20 | 20 |
| HTTP responses | 20/20 (100%) | 15/20 (75%) |
| Accepted generated answers | 17/20 (85%; Wilson 95% CI 64–95%) | 4/20 (20%; Wilson 95% CI 8–42%) |
| Extractive fallbacks | 3/20 (15%) | 11/20 (55%) |
| Request timeouts | 0 | 5/20 (25%) |
| Citation anchor validation passed | 17 | 4 |
| Citation metadata validation passed | 20 | 15 |

Qwen generation failures: two quote anchors absent from their cited passages and one response containing multiple comparisons for a decision. GPT-OSS generation failures: quote-anchor mismatches, one invalid JSON response, and one output-token-limit failure, in addition to five timeouts. See `dev_v8_operational_comparison.json` for the detailed counts.

## Interpretation and limits

This is a development-only operational comparison. It shows Qwen was substantially more reliable than GPT-OSS under the tested prompt and endpoint, but Qwen's 85% accepted-answer rate is below the proposed 95% pilot gate. GPT-OSS is not suitable for this app configuration based on its observed 20% accepted-answer rate and 25% request timeout rate.

On all 20 paired queries, Qwen's accepted-generation rate was 65 percentage points higher than GPT-OSS (paired case-bootstrap 95% CI: 45–85 points); its request-success rate was 25 points higher (95% CI: 10–45 points). These intervals describe only this small development pilot.

I reviewed the generated claim text against its supplied corpus excerpts in one pass. Qwen had 41 claim bullets across 14 answers: 39 supported, 2 partly supported, 0 unsupported; 3 additional generated responses appropriately abstained when retrieved evidence was insufficient. One case had partial issue relevance. GPT-OSS produced 5 claim bullets across 2 answers: 4 supported and 1 partly supported; its other 2 accepted generations were appropriate abstentions. Current-law validity was not checked. These are single-reviewer development judgments, not independent double review. Counts and case notes are in `dev_v8_output_quality_single_review.json`.

Retrieval was scored separately against a source-citation-reviewed silver subset of three development cases (one relevant cited precedent per case; one reviewer). Both models share the same deterministic dataset BM25 retriever. On the five results returned per query, Recall@1/3/5 = 0/0/0.33 (95% case-bootstrap CI at @5: 0–1); MRR@1/3/5 = 0/0/0.083; nDCG@1/3/5 = 0/0/0.144; Precision@1/3/5 = 0/0/0.067. This is a weak diagnostic, not a robust benchmark. The saved runs return only five candidates per query, so valid @10 scores are unavailable; their JSON scorer output should not be presented as top-10 results. Per-case rankings and intervals are in `dev_v8_qwen27b_retrieval_citation_silver_subset_scores.json` and `dev_v8_gptoss120b_retrieval_citation_silver_subset_scores.json`.

These results do **not** measure issue-extraction F1. The 40-case locked test remains untouched. Earlier prompt-v5 Qwen development review found one serious source-attribution error; that separate run is not pooled with v8.

The issue-only adapter is not integrated into the app and has not been compared with base Qwen on the fresh issue cases. Sol authentication requires an account credential beyond the Duo approval available in this session, so that GPU-side comparison has not run.

The existing 73-case adapter run against TA silver references has 30/73 schema-valid outputs and 43/73 token-limit hits. Normalized exact-match precision/recall/F1 are all 0.0 on those silver labels. This is a diagnostic string-match result only; it is not semantic issue accuracy, and there is no matching base-Qwen run. See `issue_adapter_silver_diagnostic.json`.

## Artifacts

- Qwen run: `dev_qwen38-27b_run5_v8.jsonl`
- GPT-OSS run: `dev_gpt-oss-120b_run2_v8.jsonl`
- Machine summary: `dev_v8_operational_comparison.json`
- Source-citation retrieval labels and Qwen/GPT-OSS retrieval scores: `retrieval_citation_silver_reviewed_subset.dev_single_review.jsonl`, `dev_v8_qwen27b_retrieval_citation_silver_subset_scores.json`, and `dev_v8_gptoss120b_retrieval_citation_silver_subset_scores.json`
- Protocol and annotation templates: `../MODEL_EVALUATION_PROTOCOL.md`, `issue_gold_annotations.template.jsonl`, `retrieval_gold_annotations.template.jsonl`
