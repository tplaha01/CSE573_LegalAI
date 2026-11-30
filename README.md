# Legal AI

Legal AI is a research application for finding and comparing potentially relevant Indian Supreme Court decisions about land and property. It combines lexical retrieval, an optional dense retriever, citation-graph expansion, and evidence-linked answer generation.

The project is an academic research tool. Its output needs review against the source judgments and does not establish legal correctness or replace professional advice.

## What the app does

- Searches a configured judgment corpus with BM25. It can use a processed-chunk corpus, a full-text CSV, or both.
- Optionally adds InLegalBERT/FAISS dense retrieval and combines available retrievers with reciprocal-rank fusion.
- Optionally expands candidates through a graph of reported citations and mentions. A graph edge does not prove judicial reliance.
- Returns case comparisons grounded in retrieved passages. When configured, an OpenAI-compatible model drafts the comparison; otherwise, the app returns extractive evidence.
- Validates citation identifiers and quoted excerpts. These checks do not prove that a source entails a legal claim.

The app requires a real judgment corpus and stops during startup if none is available. It does not serve synthetic precedent data.

## Run the app

Use Python 3.13. Install the base dependencies, copy the environment template, and set `LEGAL_AI_CORPUS_FILE` to a local full-text CSV. Use an absolute path; forward slashes work on Windows.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set a path such as:

```dotenv
LEGAL_AI_CORPUS_FILE=C:/datasets/case_years_with_text.csv
LEGAL_AI_ENABLE_DENSE=false
```

Then start the API:

```powershell
.venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Check <http://127.0.0.1:8000/health> to see which corpus and retrieval components loaded. The startup process builds the lexical index, so its first launch can take time for a large corpus.

### Runtime configuration

| Setting | Purpose |
| --- | --- |
| `LEGAL_AI_CORPUS_FILE` | Full-text CSV path. The app can also use approved annotation JSONL when `LEGAL_AI_ALLOW_ANNOTATION_CORPUS=true`. |
| `LEGALAI_CHUNKS`, `LEGALAI_CASES` | Processed chunk and case files for BM25 retrieval. |
| `LEGALAI_DENSE_INDEX`, `LEGALAI_DENSE_METADATA`, `LEGALAI_DENSE_MODEL` | Dense index, passage metadata, and local model paths. |
| `LEGAL_AI_ENABLE_DENSE` | Enable or disable dense retrieval. Set to `false` for a lexical-only run. |
| `LEGALAI_GRAPH_DIR` | Processed citation/reference graph directory. |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `LEGAL_AI_LLM_MODEL` | Optional full-answer model configuration. Leave credentials out of Git. |

See [`.env.example`](.env.example) for the complete set of options. A configured model name does not mean the endpoint is reachable or that its output is accurate. Use only approved public or synthetic query material with hosted endpoints; do not submit confidential case information.

## Data pipeline

The pipeline in `src/agentic_law_data/` normalizes case metadata, extracts judgment text from PDFs, creates passage chunks, builds citation/reference graphs, and emits split and benchmark artifacts. Keep source data read-only, preserve document IDs as strings, and keep PDFs and generated artifacts out of Git.

Install the development dependencies and run the pipeline with local source files and a PDF directory:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe run_pipeline.py --raw-dir data/raw --out-dir data/processed --pdf-root "D:\datasets\supreme_court_judgments"
.venv\Scripts\python.exe validate_outputs.py
```

Review the quality report, split manifest, and benchmark queries before using generated artifacts. Citation-derived relevance labels are incomplete silver labels; uncited cases are not necessarily irrelevant.

## Optional components

**Dense retrieval:** Install `requirements-retrieval.txt`, then build an InLegalBERT index:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-retrieval.txt
.venv\Scripts\python.exe models/deep_learning.py --chunks data/processed/chunks.jsonl --output-dir vector_store --max-length 64
```

Serve an index with its matching manifest, model, and metadata. The manifest records tokenizer settings used by the query encoder.

**Issue extraction:** A separate Qwen3-8B LoRA provider seam is disabled until compatible adapter weights and an inference runtime are configured. It suggests issues from party arguments only and is not the answer-generation model. See [issue extraction setup](docs/ISSUE_EXTRACTION_SETUP.md).

**Rhetorical-role classification:** Training code is in `models/classical_model_bm25.py`; install `requirements-classification.txt` only for that workflow. The current silver labels need review, and there is no classifier inference path in the app.

**Neo4j:** The offline citation graph works without Neo4j. See [`neo4j/README.md`](neo4j/README.md) for the optional local visualization.

## Evaluation

Keep data quality, retrieval, issue extraction, generated-answer support, and end-to-end behavior as separate evaluations. Use independently reviewed labels for final claims and report uncertainty and annotation coverage.

- [Current metrics scorecard](experiments/CURRENT_ALL_METRICS_SCORECARD.md) summarizes existing diagnostics and their limits.
- [Model evaluation protocol](experiments/MODEL_EVALUATION_PROTOCOL.md) describes task-specific evaluation and review requirements.
- [Retrieval annotation guide](experiments/RETRIEVAL_GOLD_ANNOTATION_GUIDE.md) explains how to create independent relevance judgments.
- [Reproducibility guide](docs/REPRODUCIBILITY.md) lists the run and artifact information to preserve.
- [Readiness status and review workflow](docs/USER_FACING_READINESS.md) records current app safeguards and remaining evidence gaps.

Do not tune on locked test queries or reviewer materials. Citation presence and quote matching are mechanical checks, not proof of legal support.

## Checks

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
git diff --check
```

These checks cover code behavior and data contracts. They do not establish legal accuracy or suitability for unsupervised use.

## Repository map

| Path | Contents |
| --- | --- |
| `app/` | FastAPI service, retrieval and answer services, and browser UI |
| `src/agentic_law_data/` | Dataset normalization, PDF text processing, graph construction, and benchmark generation |
| `models/` | Dense index builder and classification training code |
| `scripts/` | Data preparation, evaluation, and review tools |
| `docs/` | Architecture, reproducibility, readiness, and optional issue-extraction setup |
| `experiments/` | Evaluation protocols, annotation guides, scorecards, and diagnostics |
| `tests/` | Unit and integration tests |
| `data/`, `vector_store/` | Local source/generated datasets and retrieval indexes; ignored by Git |
