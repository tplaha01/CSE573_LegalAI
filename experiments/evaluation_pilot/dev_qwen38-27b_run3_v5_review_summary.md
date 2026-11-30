# Development run 3: Qwen3 non-thinking and quote validation

## Run identity

- Split: the same 20 development queries; locked test remains untouched.
- Query SHA-256: `6c29fe73a602dc54fea5562da65472244947648e77a32bbabdb681448f347738`.
- Run ID: `e6d38cd889234f259643b280f8304214`.
- Model alias: `qwen38-27b`; provider system fingerprint: `vllm-0.26.0-0963c575`.
- Prompt: `grounded-land-research-json-v5`; temperature 0; 2,400-token cap; Qwen3 thinking disabled.
- Quote check: Unicode/whitespace normalization and explicit, ordered ellipsis segments. Wording still has to occur in the cited passage; paraphrases remain rejected.
- Retrieval: BM25, top 5, one passage per case, graph disabled.
- Corpus SHA-256: `066c5531b3bb18baf1e868c736d18ca66f9b1d739c4d3ce7062fbb7ac4c5d62d`.
- Adapter: none integrated.
- Run artifact SHA-256: `ece3e5df2321ad17e4041a2bc36b67a99b5cbc275984d0b558b7febaf3261f19`.

## Observed results

- All 20 requests returned with no timeout.
- 18/20 responses (90%) passed response and quote validation. Two were blocked because a generated quote was not present in the cited passage; both fell back to extractive evidence.
- The 18 accepted responses included 3 appropriate abstentions and 15 answers with claims.
- Assistant review covered 48 claims: 36 supported, 7 partly supported, and 5 unsupported against the cited excerpts. One case (`fresh-1016981`) was marked with a serious source-attribution error: the model stated a party argument as if it were a holding.
- The 90% accepted-generation rate is below the proposed 38/40 gate. The serious error blocks a readiness claim. This is development-only and does not estimate locked-test performance.
- Reviewer worksheet: `dev_qwen38-27b_review3_v5.reviewer1.jsonl`. It is one assistant review, not independent double review. Current-law validity was not independently checked beyond the local corpus.

## Interpretation

Disabling Qwen3 thinking resolved token exhaustion and request timeouts in the development runs. The v5 quote matcher also accepts correctly segmented ellipses and typographic line-wrap differences while rejecting changed wording. Remaining failures include invalid quote anchors and a serious misattribution; generation reliability and claim support both need more development work.

The deployed model is an alias with a vLLM fingerprint, not an immutable model-weight revision. Per-case latency and cost remain unrecorded. Do not run the locked test until queries, provider versions, systems, retrieval inputs, and two-reviewer staffing are frozen.
