# User-facing readiness gate

**Status: not ready for public legal analysis.** The safeguards below are implementation work in progress; they do not establish legal accuracy, source support, current-law coverage, or operational reliability. Restrict any use to supervised research testing until the gates are completed.

## Intended scope

The application is an Indian Supreme Court land and property precedent-research prototype, matching the documented 6,954-case target corpus. It may retrieve and summarize legal sources for research, but it must not present output as legal advice or as a substitute for a lawyer. A response is usable only when a user can inspect the passages behind its claims.

The current issue-only LoRA is an issue-extraction model. It is not a full legal-analysis model and is not integrated into the application. Every normal app search requests a comparison from the configured OpenAI-compatible model. If generation is not configured, the provider fails, or the output fails evidence validation after one repair attempt, the API returns an error instead of displaying extractive results as if generation succeeded.

## Keep party case material separate from the court's decision

For each source judgment, preserve distinct fields for party-authored/attributed case material, the court's reasoning, and the court's operative conclusion. Build a research query only from the user query and party-attributed material. Keep the deciding court's reasoning and conclusion out of retrieval context and generation input; use those sections only as separately labeled targets for training or as reference material for blinded human evaluation. Do not treat section position or automatic extraction as verified labels without source review. This separation prevents the answer from leaking into the question and allows issue extraction, reasoning support, and outcome extraction to be scored as distinct tasks.

The current preparation scripts follow this boundary: `prepare_lora_data.py` puts only party-attributed arguments in the user prompt and keeps the multi-field silver annotation (including conclusion) in the assistant target; `prepare_issue_only_lora_data.py` narrows that target to `legal_issue` alone. The issue-only LoRA therefore cannot be presented as a conclusion or full-analysis model. Neither target source is independently verified gold.

## Readiness gates

1. **Verified corpus:** Serve only a configured judgment corpus with stable case and passage identifiers. The app must not serve synthetic precedent data.
2. **Temporal eligibility:** Validate query dates, exclude the query case, and exclude cases that cannot be shown to predate the query date.
3. **No answer leakage:** Build query input from user material and party-attributed arguments. Keep court findings and outcomes out of generation input. Enable court-comparison output only in an isolated evaluation setting.
4. **Claim-level evidence anchors:** Every generated claim must cite one or more retrieved passages and include an excerpt present in the cited passage. Reject malformed responses and fall back to retrieved evidence only.
5. **Human support review:** Passage presence is not proof of legal entailment. Review claims against source judgments, record unsupported or contradicted claims, and double-review part of the sample.
6. **Model and run traceability:** Record model/adapter, prompt, retrieval configuration, corpus version, dates, token limits, raw output, validation status, and review outcomes.
7. **Evaluation before comparison:** Complete the readiness review first. Only afterward compare an adapter with the unmodified base model on the same locked, human-reviewed cases and settings.

## Current blockers

- The local `case_years_with_text.csv` audit found 6,954 rows, 6,954 unique document IDs, and 6,954 records with at least 40 characters of extracted judgment text. This establishes text coverage for that snapshot, not page-level provenance, source-date correctness, or legal accuracy.
- The application loaded that CSV in a runtime smoke check and built 228,442 passages for 6,954 cases. All passages received a source-document URL. A sample extractive retrieval returned five linked judgments. The initial runtime check exposed and fixed CSV's default 128 KiB field-size limit.
- A full date audit found 10 conflicting records: nine title/header disagreements, with one of those also conflicting with the corpus year. Those records now have no eligible date and are excluded from time-bounded retrieval. The other 6,944 cases have consistent parsed dates; this includes 640 year-only dates, which remain conservatively ineligible for queries in the same year.
- The query-builder and retriever unit tests passed, and a request-level check confirmed that AI drafting is off by default. The configured remote model endpoint has not been exercised or legally evaluated.
- Passage records now retain corpus decision-date/year metadata when available; date-eligible retrieval still depends on validating the export's date fields and title parsing against source judgments. Unknown dates are excluded for time-bounded searches.
- The issue-only LoRA is not integrated into the application and is not trained for full legal analysis.
- Its latest held-out run produced 30/73 schema-valid outputs; 43/73 hit the 512-token limit. A preliminary comparison of the 30 valid outputs found 11 partial alignments and 19 material mismatches or contradictions against silver references. This is diagnostic, not a legal-accuracy score.
- The earlier held-out cases have informed prompt and training changes. They cannot serve as an untouched final test set.
- The configured `qwen38-27b` endpoint has had three exploratory 20-query development runs. With Qwen3 thinking disabled and quote formatting normalized, run 3 had 18/20 responses pass validation, but assistant review still found five unsupported claims and one serious source-attribution error. This blocks readiness and is not a final accuracy estimate. See the run summaries in `experiments/evaluation_pilot/`.
- The runtime now combines the team's processed-chunk BM25 and InLegalBERT/FAISS with the full-text CSV BM25 corpus using reciprocal-rank fusion when dense dependencies load. The offline citation graph expands candidates, but each graph candidate must still have a retrieved judgment passage before it becomes RAG evidence. Its 1,209 edges are derived silver matches, not an authoritative citation network. Confirm active components in `/health` for each environment.
- Readiness thresholds for the human-reviewed sample and serious-error rate still need to be agreed and frozen before final evaluation.

## Local safeguards being implemented

- Require a strict JSON response with claim-level citation IDs and verbatim evidence quotes.
- Treat user text and retrieved passages as untrusted data, ignore embedded instructions, and avoid attributing quotations from earlier decisions as the present court's holding without supporting context.
- Validate citation IDs and quote presence; on failure, display retrieved passages instead of generated claims.
- Preserve user-provided query fields, use only party-attributed stored arguments as automatic query context, default missing dates to today, and reject malformed dates.
- Prefer full judgment text over annotated-section JSONL; chunk source text and provide a source-document link.
- Display generated output as unverified research leads, with a visible reminder that quote presence does not establish legal support.
- The user interface requests AI comparison notes on each search. Queries and retrieved passages are sent to the configured LLM endpoint for every search with evidence; use only public or synthetic research inputs. A missing endpoint or invalid response is reported as an error, not an extractive fallback.
- Hide held-out court reasoning by default and require real corpus artifacts for app startup.
- Attach a run ID and capture model, prompt version, token cap, retrieval mode, query date, corpus hash, generated-output validation, and citation-metadata validation to each response. Raw provider output is returned only when explicitly requested for evaluation.

These safeguards reduce avoidable failure modes. They do not establish that cited passages support the generated legal propositions or that the system is ready for legal reliance.

## Human-review runbook

The model roster, task-specific comparisons, and current prerequisites are defined in [`experiments/MODEL_EVALUATION_PROTOCOL.md`](../experiments/MODEL_EVALUATION_PROTOCOL.md). Issue extraction and full app research answers are separate tracks and must not share a single performance score.

Create a **new, locked query set** that was not used to train the adapter, tune prompts, or inspect the existing 73-case run. Keep one JSON object per line in a private `queries.jsonl`; each row needs a stable `sample_id` and user-authored land/property query fields (`facts`, `legal_issues`, and/or `question`). Include `doc_id` and `query_date` when the query represents a particular judgment, so retrieval can exclude the query case and later decisions. Do not put confidential client material in this evaluation set.

A deterministic pool of 60 candidate cases is available at `experiments/fresh_readiness_candidates.jsonl`. It has zero overlap with the 1,297 doc IDs present in the LoRA train/test and prior held-out files. The candidates have exact, internally consistent dates and source links; their query fields are intentionally blank. This is a candidate frame, not an evaluation set or legal gold. Copy it to a separate file, have a reviewer verify each source and author each query without seeing model output, then lock and hash that completed query file before running the app. The candidates use corpus SHA-256 `066c5531b3bb18baf1e868c736d18ca66f9b1d739c4d3ce7062fbb7ac4c5d62d`.

```powershell
Copy-Item experiments/fresh_readiness_candidates.jsonl experiments/fresh_readiness_queries.jsonl
# Fill facts, legal_issues, and/or question in the copy after source review.
Get-FileHash -Algorithm SHA256 experiments/fresh_readiness_queries.jsonl
```

Example input row (replace the placeholders with a newly selected case and a query written without reading the model output):

```json
{"sample_id":"fresh-case-001","doc_id":"REPLACE_WITH_DOC_ID","query_date":"YYYY-MM-DD","facts":"Brief user-authored case facts","legal_issues":"A specific land or property law issue","question":"What prior Supreme Court decisions may be relevant?"}
```

Start the app with its verified corpus, then capture the run and a separate review worksheet:

```powershell
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
python scripts/run_readiness_eval.py --input queries.jsonl --output readiness_run.jsonl
```

The default run is extractive. To evaluate generated claims, explicitly opt in; the prompt and retrieved passages will be sent to the configured LLM endpoint. Use only approved public or synthetic queries:

```powershell
python scripts/run_readiness_eval.py --input queries.jsonl --output readiness_run.jsonl --use-llm --include-raw-output
```

The runner requires one unique case ID and exact ISO query date per row, records the query-set SHA-256 with each response, and captures the app health snapshot, request, run metadata, validation status, and request failures. It writes a run manifest (`readiness_run.jsonl.manifest.json`) with progress and completion state, separate `readiness_run.human_review.reviewer1.jsonl` and `readiness_run.human_review.reviewer2.jsonl` files so reviewers do not see each other's ratings, plus `readiness_run.human_review.adjudication.jsonl`. Run records and completed review rows are flushed as each sample finishes. Raw provider output is included only with `--include-raw-output`. Preserve the query set and run file as a locked evaluation artifact; do not use these queries to tune the prompt and then report them as final evaluation.

The runner will not replace existing output files unless `--overwrite` is passed. Use a new run name for each frozen run where possible. Reviewer worksheets carry a sanitized query and response but omit model name, generation mode, raw provider output, and run metadata. Keep the full run records and the system-label mapping away from reviewers until ratings are locked.

Two reviewers should independently rate each material claim against the linked source judgment: **supported**, **partly supported**, **unsupported**, **contradicted**, or **not assessable**. Record the exact source passage and whether the cited excerpt entails the claim, not only whether the quoted words appear. Separately record citation identity/validity, issue relevance, major omitted issues or counterarguments, temporal validity, abstention appropriateness, and any serious error. Resolve disagreements and preserve both original ratings. Freeze the minimum sample size and acceptable serious-error threshold before either reviewer sees outputs. These ratings are the human validation gate; the existing held-out issue-only outputs and silver-reference comparisons do not satisfy it.

Complete only the `final_review` object in the adjudication worksheet after preserving both reviewers' original rows. `scripts/summarize_readiness_eval.py` accepts one adjudication file per system (`--review SYSTEM_A=... --review SYSTEM_B=...`) and reports claim-rating distributions, case-macro rates, and paired case-level bootstrap intervals for shared samples. It treats partly supported claims as 0.5 only in the descriptive claim-support score; unsupported and contradicted claims score 0, while not-assessable claims are excluded from that score. `serious_error=true` is reported as a rate, so lower is better. Keep the system-label mapping private until review is complete, use identical locked queries for every system, and report per-case outcomes alongside aggregates. These summaries do not establish legal accuracy.
