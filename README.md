# Legal AI: Evidence-Grounded Research on Supreme Court Judgments

Legal AI is a research prototype for finding potentially comparable Indian Supreme Court judgments across areas of law and drafting case comparisons tied to retrieved judgment passages. The project examines both the retrieval system and the behavior of open-weight language models used to summarize legal evidence. It is intended for supervised research and teaching; it is not legal advice.

## Recreate the application locally

A fresh clone contains the application code, but not the course judgment corpus. The CSV is excluded from GitHub because of its size. Download the course dataset from the [Legal AI dataset folder on Google Drive](https://drive.google.com/drive/folders/1_omgPYIvnrn0WAd9yzkOA-m6iA4EnNX0). A clone plus an API key alone is not sufficient: the corpus is required for startup and retrieval.

1. Clone this repository and download the dataset folder from Google Drive. If Drive downloads it as a ZIP, extract it.
2. Place the extracted `supreme_court_judgments-20261128T034915Z-1-003` folder in the repository root, beside this README. Confirm the CSV exists at the path shown below. If you store it elsewhere, set `LEGAL_AI_CORPUS_FILE` to the CSV's absolute path.
3. Copy `.env.example` to `.env`. Add your own provider's API key and set `LEGAL_AI_LLM_MODEL` to a model available to that key. For an OpenAI-compatible provider other than OpenAI, set `OPENAI_BASE_URL` to that provider's API root. Leave it blank for the standard OpenAI API.
4. Start the app using the Windows launcher or the commands for macOS/Linux below. The first run installs the packages in `requirements.txt` and needs internet access.
5. Open <http://127.0.0.1:8000> and verify `/health` reports the expected corpus file and document count.

On Windows, run `run_app.cmd` from the repository root. It uses `uv` if installed, otherwise Python 3.13 and the `py` launcher.

On macOS or Linux, from the repository root:

```sh
python3.13 -m venv .venv
# Activate the environment: source .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Keep `.env` local; it contains credentials and is ignored by Git. The app's comparison-generation path requires a valid API key, model name, and provider configuration. Search and retrieval require the separately supplied judgment CSV. Optional dense retrieval and issue extraction require additional indexes or model files and are not needed for the standard teaching setup.

## Dataset and app scope

The app uses the full-text CSV in the course dataset bundle. Although the file is stored in a folder named `dataset_land_dispute`, its 6,954 distinct case IDs cover multiple legal areas, including income-tax decisions and encroachment-related judgments. The CSV is deliberately kept out of GitHub because it is larger than GitHub's ordinary file limit. A clean clone therefore needs the dataset placed beside this README under the following path:

```text
supreme_court_judgments-20261128T034915Z-1-003/
└── supreme_court_judgments/
    └── dataset_land_dispute/
        └── case_years_with_text.csv
```

The checked local export has **6,954 unique case IDs** and usable full text in all 6,954 CSV rows. All 6,954 IDs also appear in the IRAC index; the `irac issues` directory contains generated annotations for 1,740 of those same cases, not 1,740 additional judgments. The app searches the full judgment text across this set. It does not treat generated IRAC fields as legal evidence. The `Encroachment` directory contains classification instructions, not a separate case corpus or human-labeled encroachment set; encroachment-related judgments remain searchable by their full text, but the app does not return a separate encroachment classification. The surrounding bundle also contains 6,671 source PDFs; the app reads the full-text export, not those PDFs. The source path and corpus counts are exposed by `/health` after startup.

The Windows launcher checks for the full-text CSV, installs application requirements, and starts the local server in CPU-only full-text BM25 mode. The dataset itself is not copied or uploaded by the launcher.

Check the runtime source and counts at:

```text
http://127.0.0.1:8000/health
```

For a valid full-dataset run, `full_text_corpus_source` should be `case_years_with_text.csv`, and `full_text_corpus_documents` should be `6954` for the checked export.

The checked CSV has SHA-256 `198859c175ce62f085f70477696f0fec2b657d81ed4a5be48e9f58cd23b92d9e`. Compare this with `corpus_sha256` from `/health` to confirm that you have the same corpus version. If the document count or checksum differs, record the actual values; do not assume the metrics below apply to a different dataset snapshot.

## What is reproducible

These instructions let a reviewer recreate the local application and its full-corpus retrieval setup, provided they have the linked dataset and a compatible API key. For comparisons generated through an API, record the provider, exact model identifier, date, prompt version, and decoding settings: providers may update models, and generation may vary between calls. Retrieval results can be checked against the code revision and corpus checksum above.

The reported research pilots are not fully reproducible from a clone, dataset, and API key alone. In particular, the fine-tuned adapter, complete evaluation inputs and outputs, and all reviewer annotations are not distributed as a versioned, self-contained evaluation package here. Treat the scores below as reported pilot findings, not as results that this setup automatically regenerates. A fully repeatable research release would also need the exact model and adapter revisions, frozen case splits and prompts, de-identified predictions, gold labels, scoring code, and dependency versions, subject to data and model distribution permissions.

## Research question and system design

The project asks when retrieval and evidence constraints help an LLM produce useful legal comparisons, and whether task-specific fine-tuning improves issue extraction over the same open-weight base model. The app separates these steps so a reviewer can inspect which source passages were retrieved before assessing the generated comparison. Its retrieval and answer prompt are not limited to land or property matters.

The architecture uses full-judgment lexical retrieval as its complete-corpus baseline. Optional processed-chunk BM25 and InLegalBERT indexes can add candidates, while reciprocal-rank fusion combines the active sources. The full-text retriever remains in the shallow result path used by the default three- and five-case searches; a processed index cannot replace or silently narrow the 6,954-case corpus. Date filtering excludes later or undated decisions from historical queries. Citation-graph links are retrieval leads only: a reported reference does not establish that a court relied on the cited case.

The answer model receives the user query and retrieved passages, and must return structured claims with exact source quotes. IRAC annotations are not used as source evidence; only retrieved judgment passages can support generated claims. The app validates response shape, citation identity, and quote presence. These checks establish traceability, not legal entailment or correctness. Human review of the judgment remains necessary.

## Findings so far

### Open-weight generation pilot

In a 20-query development comparison using one prompt and decoding setup, Qwen3-8B-27B (configured as `qwen38-27b`) returned an accepted generation for 17/20 queries, compared with 4/20 for GPT-OSS-120B. The respective fallback counts were 3/20 and 11/20; GPT-OSS timed out on 5/20. A single-reviewer audit rated 39 of 41 Qwen claims as supported and 2 as partly supported. GPT-OSS produced only two substantive answers, containing 5 claims (4 supported and 1 partly supported). An earlier exploratory run also exposed unsupported claims and a serious source-attribution error. These are small development results, not a general model ranking or a legal-quality guarantee.

### Fine-tuning did not improve issue extraction in the pilot

On 11 source-reviewed development cases containing 33 reference issues, base Qwen3-8B scored **86.1% micro F1**; the LoRA adapter scored **22.2%**. The paired macro case-level difference was **−67.6 percentage points** (95% interval: −90.0 to −40.6). In a separate 12-case operational check, the base model produced schema-valid output on 12/12 cases with no truncations. The adapter produced valid output on 3/12, hit the token limit on 9/12, and returned no strictly issue-form output on 12/12. Median generation time was 2.65 seconds for the base model and 47.4 seconds for the adapter.

This is a measured negative result for this adapter, data, and task definition. It does not show that LoRA or open-weight models generally fail. The reviewed adapter outputs often truncated, omitted issues, or generated rules and holdings instead of issue statements. Target alignment is a concrete hypothesis to audit, not a proven cause.

### Retrieval and classifier pilots remain limited

The development retrieval scorecard contains only three queries and uses citations as incomplete silver relevance labels: Recall@5 was 0.333, Precision@5 0.067, MRR 0.083, and nDCG@5 0.144. The available sample is too small to support a broad retrieval claim. A rhetorical-role classifier scored 13.5 macro-F1 against partial heading-derived silver labels; it is not used to classify app input. An issue-helper comparison also changed multiple factors at once and is not causal evidence.

## Research gap and next experiments

Prior work has studied structured legal issue extraction and judicial LLM workflows, including expert-validated extraction for Italian tax judgments and issue extraction in judicial benchmarks. The project does not claim to be the first to study legal issue extraction. Its narrower question is when parameter-efficient fine-tuning improves issue extraction over the same open-weight base model on this judgment corpus, and which data, task-definition, and output-format choices explain gains or regression.

The most useful next experiments are:

1. **Audit labels and task definition.** Verify that training targets are legal issues, consistently phrased as questions, and distinguish issues from rules, holdings, and conclusions.
2. **Compare input selection.** Hold cases and targets fixed while comparing full judgments with judge-authored reasoning passages selected by rhetorical role.
3. **Separate output validity from content quality.** Compare a simple schema and constrained decoding, reporting schema validity separately from issue precision, recall, omissions, and unsupported additions.
4. **Change training factors one at a time.** Test more independently reviewed examples, target cleanup, loss masking, and LoRA settings against the unchanged base model.
5. **Measure robustness and practical use.** Report performance across judgment styles and multiple-issue cases, along with truncation, wrong issue type, latency, and reviewer agreement.

Keep the held-out cases, prompt, decoding, and output schema fixed for each paired comparison. Do not tune against the locked test set. Report the pilot size and uncertainty, and have independent reviewers create or validate the gold labels.

## Repository contents

| Path | Purpose |
|---|---|
| `app/` | Browser UI, API, retrieval, and grounded generation |
| `run_app.ps1` | Windows setup and one-command local launch |
| `src/agentic_law_data/` | Data normalization, text processing, graph, and benchmark pipeline |
| `models/` | Classification and semantic retrieval prototypes |
| `scripts/` | Dataset preparation, evaluation, and training utilities |
| `experiments/` | Evaluation outputs and research analyses |
| `docs/` | Technical notes and issue-extraction setup |
| `tests/` | Unit and data-contract tests |

The raw course dataset, `.env`, local model weights, and generated run outputs are ignored by Git. Only source, configuration templates, and reviewed documentation belong in the GitHub repository.
