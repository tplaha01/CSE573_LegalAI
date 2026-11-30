# Legal AI

Legal AI is an evidence-grounded case research application for exploring potentially comparable Indian Supreme Court land and property decisions. It combines lexical and semantic retrieval, optional citation-graph expansion, and cited case-comparison generation. It is an academic software engineering deliverable and research tool; it does not replace legal research or professional judgment.

## What is integrated

| Component | Current implementation | Runtime status |
|---|---|---|
| Dataset pipeline | Case normalization, judgment text extraction and chunking, provenance, temporal splits, citation/reference graph, and validation in `src/agentic_law_data/` and the pipeline entry points | Source included; corpus and runtime artifacts are fetched/generated separately |
| Lexical retrieval | BM25 over processed chunks and a full-text judgment CSV fallback | Loaded when the corresponding corpus files are configured |
| Dense retrieval | InLegalBERT embeddings indexed with FAISS; query length follows the index manifest | Loaded when index, metadata, model, and optional dependencies are available |
| Hybrid retrieval | Reciprocal-rank fusion across available BM25 and dense sources; query-field weighting and per-case result handling | Used when multiple sources load |
| Citation graph | Bounded graph expansion from reported citation/reference links | Loaded when the processed graph is present; edges indicate reported references, not judicial reliance |
| Research answer | Existing configured OpenAI-compatible model path (default model name `qwen38-27b`) generates comparisons grounded in retrieved passages, with validation and extractive fallback | Requires endpoint credentials and is reported by `/health`; configure only for approved, non-confidential inputs |
| Issue extraction | Separate optional Qwen3-8B plus LoRA provider seam, constrained to party arguments | Disabled until adapter weights and a compatible provider/runtime are supplied; it is not the research-answer model |
| Rhetorical-role classification | TF-IDF/SVM and CRF training code in `models/classical_model_bm25.py` | Training code only; no trained classifier artifact or app inference path is included |

The application reports its actual loaded retrieval and generation configuration at `GET /health`. A configured model name is not evidence of model quality. The citation validator checks citation/quote presence and output structure; it does not establish legal entailment, correctness, or current treatment of a decision.

## Quick start

Use Python 3.13 for the application runtime. Install the base and retrieval dependencies, then place the release runtime bundle in the repository root (or configure artifact paths explicitly):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-retrieval.txt
Copy-Item .env.example .env
# Download and unpack the `runtime-artifacts.tar.gz` asset from the repository's
# `legalai-runtime-2026-11-29` GitHub release into this repository root.
.venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. The release bundle is large and intentionally not committed to Git. If it is unavailable, the API requires configured retrieval corpus/index artifacts and will not silently substitute mock data. For a lexical-only run, provide the processed chunks or a full-text CSV and set `LEGAL_AI_ENABLE_DENSE=false`.

The full-text fallback is optional. Set `LEGAL_AI_CORPUS_FILE` to an absolute or repository-relative CSV path, or to an approved JSONL only when `LEGAL_AI_ALLOW_ANNOTATION_CORPUS=true`. The default `.env.example` leaves this unset to avoid a machine-specific path. Keep `.env`, credentials, datasets, model weights, and generated indexes out of Git.

### Model configuration

Set `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `LEGAL_AI_LLM_MODEL` in `.env` for the full-answer model. The supplied example uses `qwen38-27b`; this stays independent from the Qwen3-8B issue adapter. Without a configured endpoint, the app returns extractive evidence output. Do not submit confidential case material to a hosted model endpoint.

The issue-extraction adapter is deliberately disabled by default. See [`docs/ISSUE_EXTRACTION_SETUP.md`](docs/ISSUE_EXTRACTION_SETUP.md) for the required base revision, adapter revision/weights, provider, and validation contract. Its output is a user-reviewed list of suggested issues only.

## Build the data pipeline

Place the approved source metadata/citation inputs under `data/raw/`; keep judgment PDFs outside Git. Run the pipeline with a local PDF directory and, where needed, an explicit PDF manifest:

```powershell
.venv\Scripts\python.exe run_pipeline.py --raw-dir data/raw --out-dir data/processed --pdf-root "D:\datasets\supreme_court_judgments"
.venv\Scripts\python.exe validate_outputs.py
```

Review the emitted quality report, split manifest, and benchmark query set before building model artifacts or reporting results. Keep document identifiers as strings, preserve source provenance, split by case, and apply strict historical eligibility. Citation edges are incomplete silver relevance labels; uncited cases are not necessarily irrelevant. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Build retrieval artifacts

The processed-chunk BM25 retriever builds from the data pipeline output at app startup. To build the dense InLegalBERT index, install `requirements-retrieval.txt` and run:

```powershell
.venv\Scripts\python.exe models/deep_learning.py --chunks data/processed/chunks.jsonl --output-dir vector_store --max-length 64
```

Use the released index and its manifest together when possible. The manifest records index parameters such as tokenizer maximum length; query encoding must match the index. Do not replace a release artifact with a locally rebuilt index without recording its source data hash, model revision, and build configuration.

## Classification status

`models/classical_model_bm25.py` contains the current TF-IDF/LinearSVC and CRF training pipeline plus BM25 index construction. Install its optional dependencies from `requirements-classification.txt` only when running training. The code expects processed sentence records and a case-level split manifest. Its rhetorical-role labels are section-derived silver labels and require review. No trained classifier artifact is committed, and the app does not currently call this classifier; therefore classification predictions are not part of the running product or its legal analysis.

## Evaluation and submission evidence

Follow [`experiments/MODEL_EVALUATION_PROTOCOL.md`](experiments/MODEL_EVALUATION_PROTOCOL.md). Report separate evidence for:

- Data coverage, provenance, temporal eligibility, and pipeline validation.
- Retrieval quality (for example Recall@K, MRR, nDCG@K) against a frozen, independently reviewed gold set, alongside the limitations of citation-derived silver labels.
- Classification only if reviewed labels and a trained artifact exist; report macro-F1 and class-level results separately.
- Citation validity, source passage support, and legal-analysis quality as separate measures. Quote matching alone is not support.
- End-to-end behavior, unavailable-component fallbacks, and qualitative errors.

Do not use locked test queries or reviewer materials for model tuning. Do not present diagnostic silver-set results as final evidence. Existing exploratory results and annotation materials are stored under `experiments/`; consult their status and provenance before citing them.

## Checks

Run the repository checks after installing the corresponding dependencies:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
git diff --check
```

The tests validate software behavior and data contracts. They do not demonstrate legal accuracy, effectiveness, or suitability for unsupervised use.

## Repository layout

```text
app/                 FastAPI service, retrieval/RAG services, and web UI
src/agentic_law_data/ Dataset normalization, text, graph, and benchmark pipeline
models/              Current BM25/CRF/SVM training and InLegalBERT index builder
scripts/              Pipeline, validation, artifact, and evaluation entry points
data/                Local source and generated data (ignored by Git)
vector_store/        Local dense indexes and metadata (ignored by Git)
docs/                Architecture, setup, validation, and handoff notes
experiments/          Evaluation protocols, annotation guidance, and diagnostics
tests/               Pipeline and app component tests
```
