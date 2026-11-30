# Development run 1: initial model behavior

## Run identity

- Split: 20 development queries only; the 40 locked test queries were not run.
- Query file SHA-256: `6c29fe73a602dc54fea5562da65472244947648e77a32bbabdb681448f347738`.
- Run ID: `030724d8d6ec403dbab6ddf6ef96dcdc`.
- Configured model alias: `qwen38-27b` (provider model revision was not exposed/recorded).
- Prompt: `grounded-land-research-json-v2`; token limit: 1200; temperature: 0.
- Retrieval: BM25, top 5, one passage per case, graph disabled.
- Corpus: `case_years_with_text.csv`, SHA-256 `066c5531b3bb18baf1e868c736d18ca66f9b1d739c4d3ce7062fbb7ac4c5d62d`.
- Adapter: none integrated.
- Run artifact SHA-256: `a5ef9a19362ca25ca8d3208bd9bfb904a58dc5e30cd899a702b10adc965e72cd`.

## Observed results

- 20 requests attempted; 2 timed out.
- Of 18 HTTP responses, 17 model outputs failed JSON or citation-anchor validation and the app fell back to extractive passages. Offline parsing found 12 empty model contents and 5 non-JSON outputs among those failures.
- One output passed generation validation. It returned a reasoned abstention because none of the five retrieved passages addressed the query. The abstention was appropriate for the evidence supplied, but the retrieved authorities were mostly irrelevant. No substantive legal claim was available to rate.
- Thus, 1/20 requests produced an accepted generated answer (5%); 17/20 failed output validation (85%); 2/20 timed out (10%). These are development diagnostics, not a model-quality estimate.
- Assistant reviewer worksheet: `dev_qwen38-27b_review1.reviewer1.jsonl`. The other reviewer worksheet remains blank. The two timeout cases are explicitly recorded as not rateable.

## Interpretation and next development step

This run does not support a claim about legal-answer accuracy: only one model answer passed the app's output checks, and that answer abstained. The immediate issues to investigate on development cases are why the configured endpoint returns empty or non-JSON content, why requests time out, and whether retrieval is surfacing useful authorities. Do not tune from the 40-case locked test set. Re-run development cases only after a configuration or prompt change, save it as a new run, and retain this run unchanged.

The query drafts are still marked as awaiting human wording/scope confirmation. This initial run was made on the development split at the user's direction to inspect model behavior; it is not a frozen evaluation. The provider model alias is known, but its exact backend revision and per-case latency/cost are not recorded.
