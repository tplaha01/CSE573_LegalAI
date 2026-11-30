# Development run 2: Qwen3 output-control probe

## Run identity

- Split: the same 20 development queries as run 1; no locked-test cases were run.
- Query SHA-256: `6c29fe73a602dc54fea5562da65472244947648e77a32bbabdb681448f347738`.
- Run ID: `900d4ccc33b9453faab18a52f962c403`.
- Model alias: `qwen38-27b`; provider returned system fingerprint `vllm-0.26.0-0963c575`.
- Prompt: `grounded-land-research-json-v4`; temperature 0; 2,400-token cap; Qwen3 thinking disabled with vLLM `chat_template_kwargs`.
- Retrieval: BM25, top 5, one passage per case, graph disabled.
- Corpus: `case_years_with_text.csv`, SHA-256 `066c5531b3bb18baf1e868c736d18ca66f9b1d739c4d3ce7062fbb7ac4c5d62d`.
- Adapter: none integrated.
- Run artifact SHA-256: `358bebfab6c99f9496af7c5c7055ccba6c133a752b18f2e177d9699c9d79136`.

## Observed results

- All 20 requests returned; no request timeouts.
- 15/20 responses (75%) passed JSON and quote-anchor checks. Five were rejected because a generated quote did not occur in the cited passage. They were rendered as extractive fallback, so they are generation/grounding failures rather than answer-quality successes.
- The 15 accepted outputs included 3 appropriate abstentions and 12 answers with claims.
- Assistant review covered 38 claims: 28 supported, 5 partly supported, and 5 unsupported against their cited judgment excerpts. Two cases were marked with serious errors: `fresh-1016981` presented a party argument as a holding; `fresh-1797739` applied a Bombay statute proposition to a query about Hyderabad tenancy law.
- The accepted-generation rate is below the proposed 38/40 development-to-test operational gate. The serious errors also block any readiness claim.
- Reviewer worksheet: `dev_qwen38-27b_review2_v4.reviewer1.jsonl`. This is one assistant review; it is not independent double review or legal advice. Current-law status was not independently checked beyond the corpus snapshot.

## Interpretation

Disabling Qwen3 thinking stopped the token-limit failures in this 20-case run, but quote-anchor failures remain, and accepted answers still include unsupported or materially misattributed claims. The system is not ready for a locked-set evaluation. Use development cases to improve quote copying and claim attribution, then rerun development under a new prompt version. Keep the 40-case locked test untouched until query wording is source-confirmed, the comparison configuration is fixed, and two reviewers are ready.

The endpoint exposed a model alias and vLLM system fingerprint, but not an immutable model-weight revision. Per-case latency and cost are not captured. These must be addressed before a controlled model comparison.
