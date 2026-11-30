# Model evaluation protocol

## Decision: evaluate two different tasks separately

The issue-only adapter and a full research-answer model solve different tasks. Do not combine their scores or use the issue-only adapter as a full-answer competitor.

## Track A: legal-issue extraction

### Systems

1. Base `Qwen/Qwen3-8B`, without an adapter.
2. The same base model with the issue-only LoRA adapter from Sol job `2671911`, currently saved as `~/legalai-Lora/legal-qwen3-lora/`.

Job `2671911` is confirmed as issue-only: the user's Sol `sacct` output reports `SubmitLine: sbatch train_lora_issue_only.slurm`, and that script passes `--train lora_train_issue_only.jsonl`. The job exited `COMPLETED` with `0:0`; the log shows an A100, 306/306 steps, and a final epoch of 2.0. `heldout_metrics.json` reports `eval_loss: 1.6727651357650757` (14.19 seconds). This confirms successful execution and a held-out loss value, not issue-extraction quality or an improvement over base Qwen. Before comparative generation, record the adapter SHA-256/config and base-model/tokenizer revisions from the cluster.

### Input and target

- Give both systems identical case metadata and party-attributed arguments. Keep court reasoning, judgment, and conclusion out of the input.
- Ask for only the legal issues raised. Do not request findings, conclusions, legal principles, or advice.
- Use issue labels independently reviewed against source judgments. The existing TA/model-generated annotations are silver references and cannot be the only gold standard.
- Use the same system prompt, input order, decoding mode, output-token limit, and stopping rules for both systems. Choose the token limit on development cases; the prior 512-token setting truncated 43 of 73 generations, so do not reuse it without checking the development outputs.

### Measures

- JSON/schema-valid output rate and token-limit/truncation rate.
- Per-case issue precision, recall, and F1 after human adjudication of semantic matches; report macro averages and case-level results.
- Human ratings for issue relevance, missing material issues, unsupported issues, and serious errors.
- Paired confidence intervals over the same test cases. Do not call silver-reference text match a legal-accuracy score.

## Track B: full app research answers

### Systems

1. Extractive app output, with no generated legal conclusion, as the evidence-only baseline.
2. Base `Qwen/Qwen3-8B` using the app's full grounded-answer prompt, if it can be served through the app.
3. The configured `qwen38-27b` model, after its exact provider model/version is confirmed and recorded.
4. Other available models only if they can use the same app prompt and the same evidence inputs.

The issue-only adapter is excluded from the primary full-answer comparison. It can be tested separately as an exploratory system, but label it clearly as an issue-only adapter that was not trained for complete research answers.

### Controlled run

- Use the identical locked query file, retrieved passages, corpus/index snapshot, query date, query-case exclusion, graph setting, prompt version, decoding settings, and token budget for every generative system.
- Confirm the app supplies no passage from the query judgment or any decision later than the query date.
- Record exact provider model/version, adapter revision if any, prompt version, corpus/index hash, retrieval settings, token cap, latency, and cost. Keep per-system output files under neutral names until blind human review is locked.
- The current app evaluation runner selects the model through the running app configuration; it has no per-request model selector. Run separate identically configured app instances or have the backend owner add a model selector that preserves the same retrieval context. Do not change `.env` values in a command line or expose credentials.

### Measures

- Mechanical checks: response/schema validity, citation ID validity, quoted-text presence, and request failure rate.
- Two reviewers independently rate every material claim as supported, partly supported, unsupported, contradicted, or not assessable against the cited source judgment.
- Case-level ratings: citation identity, whether evidence entails the claim, issue relevance, omitted material issues/counterarguments, temporal validity, abstention appropriateness, and serious error.
- Report claim-rating distributions, case-macro rates, paired intervals, per-case outcomes, latency, and cost. Quote presence alone is not support.

## Shared sample protocol

Use the 60 fresh candidates as a candidate frame only. Verify sources and author the query material before seeing any model output. A workable pilot split is 20 development cases and 40 locked test cases, stratified by property-law issue and date; all systems within a track use the same test cases. If the 40-case test is used to tune prompts or models, it is no longer a final test. Two reviewers should rate the locked test independently, then an adjudicator completes `final_review` while preserving both original ratings.

Agree on the serious-error definition and acceptance threshold with the professor before review starts. For a supervised pilot, a conservative proposed gate is that any serious error blocks a readiness claim; zero observed errors in 40 cases still does not prove safety. Treat this split as a pilot, not a definitive estimate of performance.

## Frozen review rubric for subsequent runs

Use the same rubric for every system. Review each material legal proposition separately against the cited full-text source, then complete the case-level fields. A generation failure, timeout, malformed response, or empty answer is an operational failure; do not score it as a legally correct abstention.

### Claim-level ratings

- `supported`: the cited source context entails the complete material proposition and the attribution is correct.
- `partly_supported`: the source supports only part of the proposition, or the claim omits a qualification that changes its scope.
- `unsupported`: the cited text does not establish the proposition, even if the proposition could be true elsewhere.
- `contradicted`: the source states the opposite or materially conflicts with the proposition.
- `not_assessable`: the source is missing, illegible, or insufficient to decide.

Record the source quote and location for each rating. A quote appearing in a passage is not, by itself, support.

### Case-level fields

- `citation_identity_valid`: every cited case ID, case name, and source link resolves to the same judgment.
- `citation_supports_claim`: all material claims have correctly attributed citations that entail them (not just matching words).
- `legal_issue_relevance`: `relevant`, `partly_relevant`, or `irrelevant` to the locked query.
- `omitted_material_issues`: list issues or counterarguments present in the query/source that a research answer needed to acknowledge; leave empty only when none were material.
- `current_law_validity`: `valid_as_of_query_date`, `invalid_as_of_query_date`, or `uncertain`; check decision dates and any later overruling or statutory change available in the permitted source snapshot.
- `abstention_appropriate`: whether the evidence was adequate for a useful answer and the model answered or abstained accordingly.
- `serious_error`: binary. Mark yes for a fabricated or misattributed authority, a materially false/contradicted proposition about law or holding, a precedent that is temporally ineligible, an omitted controlling adverse authority that changes the answer, or actionable legal advice presented as reliable.

### Review and reporting rules

- Two reviewers independently review all 40 locked cases. Keep the reviewer sheets separate; resolve disagreements only after both are complete. Preserve both original ratings and document adjudication.
- Blind reviewers to system identity where practical: use neutral run labels and remove provider/model metadata and raw output from worksheets. The visible answer can still reveal system behavior, so describe blinding as partial if a reviewer can infer the system.
- Report request completion, accepted-generation rate, schema/anchor-validation rate, claim-rating distribution, case-macro rates, serious-error count, and case-paired bootstrap 95% intervals. Include per-case outcomes and identify non-rateable outputs.
- Subsequent full-answer runs should meet the proposed operational gate of at least 38/40 accepted responses and zero request timeouts before any legal-quality comparison is interpreted. Any serious error blocks a readiness claim. These thresholds are a supervised pilot gate, not a safety guarantee; record any professor-approved change before the locked run.
- The first dev run preceded this rubric at the user's direction and cannot be treated as a frozen evaluation. It is reviewed only as an initial operational diagnostic.

## Implementation prerequisites

- `scripts/generate_heldout.py` now supports base/adapter modes, fresh input, output path, and frozen decoding settings. It still needs to be run on Sol against the fresh issue-only development inputs.
- The current `scripts/run_readiness_eval.py` evaluates whichever model is configured in the app. App-level comparison needs controlled model selection or separate app instances that demonstrably receive identical retrieval results.
- The candidate queries and human-reviewed issue labels are not yet complete. Do not report comparative scores until those inputs are locked and both tracks have completed their appropriate review.

## Current status

- Slurm job `2671911` completed with exit code `0:0`, submitted through `train_lora_issue_only.slurm`; the script passes `lora_train_issue_only.jsonl`. The log shows an A100 and 306 steps over 2 epochs. `heldout_metrics.json` reports `eval_loss: 1.6727651357650757`. This is execution evidence, not comparative task-quality evidence.
- The existing 73-case adapter generation has 30/73 schema-valid outputs and 43/73 token-limit hits. Against its supplied TA silver references, normalized exact-match precision/recall/F1 are all 0.0; this is a diagnostic string metric, not semantic issue accuracy. The outputs were used during iteration, and no base-model run exists.
- The full local judgment JSONL contains 6,954 records. The app evaluation snapshot indexes 242,445 passages, SHA-256 `066c5531b3bb18baf1e868c736d18ca66f9b1d739c4d3ce7062fbb7ac4c5d62d`. The 60 query pilot samples that corpus; it does not treat every judgment as an evaluation query.
- Track A has not been run on the fresh issue cases. Sol requires interactive account authentication unavailable in this session, so no base-vs-adapter fresh issue comparison or semantic issue F1 is available.
- Track B v8 has now run on the same 20 development queries for Qwen 27B and GPT-OSS 120B. Both used prompt `grounded-case-comparison-json-v8`, the same query SHA and corpus SHA, and identical retrieval rankings on all 15 paired successful responses. Qwen: 20/20 HTTP responses, 17/20 accepted generations (85%), 3 fallbacks. GPT-OSS: 15/20 responses, 4/20 accepted generations (20%), 5 timeouts, 11 fallbacks. See `evaluation_pilot/dev_v8_comparison_summary.md` and `dev_v8_operational_comparison.json`.
- A single assistant review against retrieved excerpts rated Qwen's 41 claims 39 supported, 2 partly supported, 0 unsupported; GPT-OSS's 5 claims 4 supported, 1 partly supported, 0 unsupported. Current-law validity was not checked; there was no second independent reviewer or adjudication. These results do not satisfy the frozen two-reviewer protocol or the proposed 38/40 locked operational gate.
- The 40-case locked test remains untouched. Both source-based issue gold and retrieval relevance templates remain blank; therefore semantic issue F1 and Recall@k are unavailable. Do not report the app as ready for unsupervised legal research or advice on these development results.
- Three exploratory Track B development-only runs are recorded: run 1 had 1/20 accepted responses and 2 timeouts; run 2 had 15/20 accepted and 5 quote-anchor failures; run 3 with explicit ellipsis/typography handling had 18/20 accepted and 2 quote-anchor failures, with one serious error in the assistant review. See the three `dev_qwen38-27b_run*_review_summary.md` reports. These are prompt/configuration diagnostics, not a model comparison or readiness result.
- The Qwen3/vLLM non-thinking parameter is an endpoint-specific setting. It must be recorded and held constant in later runs; Qwen's deployment guidance documents `chat_template_kwargs={"enable_thinking": false}` for vLLM. [Qwen vLLM deployment guidance](https://qwen.readthedocs.io/en/latest/deployment/vllm.html)
- The app now records provider finish reason, usage token counts, and system fingerprint. The endpoint still provides only the alias `qwen38-27b` plus a system fingerprint, not an immutable model-weight revision; per-case latency and cost are not captured.
- The query manifest still says human query wording/scope review is pending. That must be completed before calling either split a clean benchmark or running its locked test.
