# Legal AI: Evidence-Grounded Case Research for Indian Supreme Court Judgments

Legal AI is a research prototype for finding and comparing potentially relevant Indian Supreme Court decisions on land and property disputes. A user describes a dispute, selects the legal question of interest, and receives precedent candidates with source passages. Every normal app search requests a structured comparison from the configured language-model endpoint and returns it only after evidence checks pass. If the endpoint is unavailable or the response remains invalid after one repair attempt, the app reports an error rather than silently substituting extractive text.

The project asks how retrieval and language models can make precedent research more inspectable while respecting source provenance and the date of the query. It does not provide legal advice. Its retrieved cases and generated text require review against the full judgments and later treatment.

## Research questions

The work is organized around four questions:

1. **Retrieval:** How well do lexical, dense, and citation-graph methods find useful precedents when case identity, provenance, and historical eligibility are enforced?
2. **Research answers:** Under the same evidence and prompt, how do available language models differ in operational reliability, citation anchoring, and human-rated support?
3. **Issue extraction:** Does parameter-efficient fine-tuning improve legal-issue extraction over the same open-weight base model, and what failure modes explain an improvement or regression?
4. **Evaluation design:** Which data and annotation choices are needed to distinguish a fluent answer, a correctly formatted answer, and a legally supported answer?

The current results address only parts of these questions. They are development diagnostics; the locked test set has not been run.

## System design rationale

Legal precedent research depends on knowing which document a passage came from, what date applies to it, and whether it actually supports the proposition for which it is cited. The architecture makes those properties explicit at each stage.

**Corpus and provenance.** The pipeline normalizes case identifiers as strings and carries source, page, chunk, and date information through text extraction and retrieval. Conflicting or unknown dates cannot establish historical eligibility. This supports query-date filtering and exclusion of the case being researched. The current runtime snapshot contains 6,954 judgment records and 242,445 passages; check `/health` for the corpus hash and components loaded in a particular run.

**Retrieval before generation.** BM25 provides a transparent wording-based baseline over full-text judgments and/or processed chunks. InLegalBERT/FAISS is an optional dense retriever. When more than one source is available, reciprocal-rank fusion combines their ranked candidates. The citation graph can expand the candidate set, but its edges represent reported citations or mentions, not judicial reliance. A graph candidate must still have a retrieved judgment passage before it can ground an answer.

**Evidence-linked answers.** The answer service requests structured comparisons with case and passage identifiers and quoted excerpts. It retries once when schema or quote validation fails. If validation still fails, the app reports an error instead of presenting extractive output as an AI comparison. These checks catch format and linkage errors; a matching quote does not prove that the passage entails the claim. Human source review is still required.

**Separate issue extraction.** Issue extraction is a distinct optional Qwen3-8B LoRA path that receives case title and party arguments. It is not the full-answer model and cannot see court reasoning through that endpoint. It remains disabled by default; users can enter issues manually. Keeping the tasks separate makes it possible to evaluate issue identification without conflating it with precedent retrieval or legal analysis.

## Results and limitations

All numbers below come from small development evaluations recorded in the [metrics scorecard](experiments/CURRENT_ALL_METRICS_SCORECARD.md). They describe the tested runs only, not general model capability or legal accuracy.

### Full-answer generation

In app development run v8, Qwen 27B and GPT-OSS 120B were run on the same 20 development queries with the same prompt, corpus, deterministic BM25 top-five results, and decoding configuration. GPT-OSS is an open-weight model. “Accepted” means the app accepted a generated answer after its mechanical checks; it does not mean the answer was legally correct.

| Measure | Qwen 27B | GPT-OSS 120B |
| --- | ---: | ---: |
| HTTP responses | 20/20 | 15/20 |
| Accepted generated answers | 17/20 (85%) | 4/20 (20%) |
| Extractive fallbacks | 3/20 | 11/20 |
| Timeouts | 0/20 | 5/20 |
| Citation-anchor and quote-presence checks passed | 17/20 | 4/20 |

Qwen’s accepted-generation rate was 65 percentage points higher in this paired development run (case-bootstrap 95% CI: 45 to 85 points). A single reviewer assessed 41 Qwen claims as 39 supported, 2 partly supported, and 0 unsupported; the five substantive GPT-OSS claims were rated 4 supported and 1 partly supported. The GPT-OSS support sample covers only two substantive answers. There was no second reviewer or adjudication, current-law validity was not checked, and the v8 ratings do not replace the earlier exploratory review that identified unsupported claims and a serious source-attribution error. These results show a difference in these runs, not a reliable ranking of the models.

### Fine-tuned Qwen3-8B issue extractor

The pilot did **not** improve on the base model. On 11 source-reviewed development cases (33 reviewed issues, one reviewer), the base Qwen3-8B achieved **86.1% micro F1**; the fine-tuned LoRA achieved **22.2%**. The paired adapter-minus-base macro case F1 difference was −67.6 points (95% CI: −90.0 to −40.6 points). The adapter omitted issues and often produced rules or holdings instead of issue statements.

Operational behavior pointed in the same direction. In a separate 12-case run, base Qwen produced 12/12 schema-valid outputs and had no token-limit hits; the adapter produced 3/12 schema-valid outputs and hit the token limit on 9/12. Its strict issue-question-form compliance was 0/12. Mean latency was 2.65 seconds per case for base Qwen and 47.40 seconds for the adapter. The semantic comparison is small, development-only, and single-reviewed; it does not show that LoRA or open-weight models generally fail. It shows that this fine-tuning run, with these targets and settings, performed substantially worse than its baseline.

An earlier, separate 73-case adapter diagnostic had 30/73 schema-valid outputs and 43/73 token-limit hits; its exact string-match F1 against silver references was zero. That string metric is not semantic issue accuracy and there was no paired base run for those cases. The 11-case source-reviewed comparison is the more meaningful task-quality result, but it too needs independent replication.

### Retrieval and other diagnostics

The available retrieval labels cover only three development queries, each with one reviewed citation-derived relevant case. On deterministic BM25, Recall@5 was 0.333, Precision@5 was 0.067, MRR was 0.083, and nDCG@5 was 0.144. Confidence intervals are wide, and citation links are incomplete silver labels rather than full relevance judgments. These numbers are a warning about the current evidence base, not a stable estimate of retrieval quality. The saved runs returned five candidates, so a valid top-ten score is not available.

A TF-IDF/LinearSVC rhetorical-role classifier achieved 13.5% macro F1 on partial, heading-derived silver labels; most candidate test cases had no explicit heading labels. The classifier is training code only and is not used by the app. An issue-helper A/B run also favored helper-off in accepted answers, but only three helper-on cases received adapter suggestions and six provider calls failed. The runs were sequential and confounded, so the difference is not causal. See the scorecard for the complete results and limitations.

## Related work and future research

Legal issue extraction has been studied. [Piccioli et al. (2026)](https://arxiv.org/abs/2607.03325) describe structured issue extraction for Italian tax judgments with expert validation. [TriBench-Ko (2026)](https://arxiv.org/abs/2605.03792) is a Korean judicial-workflow benchmark that includes issue extraction. [SLOT (EMNLP 2025)](https://aclanthology.org/2025.emnlp-industry.32/) evaluates schema accuracy separately from content fidelity in structured model output. This project should not claim that issue extraction itself is new. Its research contribution to establish is a controlled comparison of an open-weight model against its own base model on this Indian judgment corpus, together with an analysis of when and why task-specific fine-tuning regresses.

The current regression suggests several testable directions; it does not yet establish their causes:

1. **Audit task and label alignment.** Review whether training targets consistently phrase legal issues as questions or mix them with rules, holdings, and conclusions. The adapter’s output pattern makes this a concrete hypothesis to test.
2. **Vary input selection.** Compare party arguments, full judgments, and judge-authored passages selected by rhetorical role on identical cases and targets. First validate the rhetorical-role labels; the current classifier is not reliable enough to assume those selections are correct.
3. **Separate format from meaning.** Compare the current schema with simpler output or constrained decoding. Report schema validity, truncation, and semantic precision/recall/F1 separately; formatting repair cannot make an incorrectly identified issue correct.
4. **Change training factors one at a time.** Test independently reviewed examples, corrected targets, loss masking, and LoRA settings against the unchanged base model. Do not infer a training gain from held-out loss alone.
5. **Measure robustness and usability.** Evaluate across judgment styles and cases with multiple issues. Record omissions, wrong issue type, unsupported additions, truncation, latency, and annotator agreement alongside case-level scores.

A defensible next comparison would include base, prompt-only, and revised-adapter systems on the same independently reviewed examples. Hold model revision, input, prompt, decoding, and output schema constant; use development cases for iteration and preserve an untouched locked test set for the final report. The detailed [evaluation protocol](experiments/MODEL_EVALUATION_PROTOCOL.md) defines the review and reporting procedure. The present evidence supports a negative result for one pilot run, not a conclusion about fine-tuning in general.

## Running the application

The corpus, indexes, model weights, and credentials are local or release artifacts and are not committed. Use Python 3.13 and configure a real judgment corpus and a working model endpoint; the app does not serve mock precedents.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set an absolute full-text CSV path and working model credentials in `.env` (use forward slashes on Windows), for example:

```dotenv
LEGAL_AI_CORPUS_FILE=C:/datasets/case_years_with_text.csv
LEGAL_AI_ENABLE_DENSE=false
OPENAI_API_KEY=your-approved-endpoint-key
OPENAI_BASE_URL=https://your-approved-openai-compatible-endpoint/v1
LEGAL_AI_LLM_MODEL=your-model-name
```

Then launch the app and inspect its runtime configuration:

```powershell
.venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000
Invoke-RestMethod http://127.0.0.1:8000/health
```

The first startup builds the lexical index and can take time. The UI defaults to three decisions. Each model request has a 45-second timeout with no hidden client retries; a response that fails quote or schema validation gets one repair attempt. At most two model requests are made before the app returns a visible error. Choosing five or ten decisions can take longer. Normal app searches require a configured AI endpoint; only explicit evaluation requests can disable generation. To use dense retrieval, install `requirements-retrieval.txt` and provide a compatible FAISS index, manifest, metadata, and model. Use only an approved endpoint; configured credentials do not establish that its answers are correct.

For the data pipeline, install its base dependencies with `python -m pip install -r requirements.txt`, then run `python scripts/run_pipeline.py --raw-dir data/raw --out-dir data/processed --pdf-root <PDF_DIRECTORY>`. Validate outputs with `python scripts/validate_outputs.py`. Optional model workflows have separate dependency lists: `requirements-classification.txt` for classifier training and `requirements-issue-extraction.txt` for the separate issue-only inference runtime.

Run the unit and integration suite with:

```powershell
.venv\Scripts\python.exe -m pip install "reportlab>=4.0,<5.0"
.venv\Scripts\python.exe -m unittest discover -s tests -v
git diff --check
```

See [architecture](docs/ARCHITECTURE.md), [reproducibility](docs/REPRODUCIBILITY.md), [readiness status](docs/USER_FACING_READINESS.md), and [script inventory](scripts/README.md) for implementation details. Keep raw judgments, locked queries, reviewer materials, model weights, local environment files, and credentials out of Git.
