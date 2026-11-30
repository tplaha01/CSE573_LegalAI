# Architecture and component boundaries

## Request path

1. The browser sends case title, party arguments, legal issues, and optional research context to `POST /api/analyze`.
2. `app/services/query_builder.py` assembles a weighted retrieval query from the submitted fields. Manual issue entry remains available independently of issue extraction.
3. `app/services/hybrid_retriever.py` combines available processed-chunk BM25, InLegalBERT/FAISS, and full-text corpus BM25 candidates using reciprocal-rank fusion. Temporal eligibility, deduplication, and source provenance are applied by the retrieval components.
4. `app/services/graph_rag.py` may add bounded neighbors from the citation/reference graph. A graph edge means the source data reports a citation or mention; it does not establish that a court relied on the cited decision.
5. `app/services/rag.py` builds case comparisons from retrieved decisions and passages. The full-answer model path is configured separately through `LEGAL_AI_LLM_MODEL` (example `qwen38-27b`). Normal app searches request a generated comparison; schema or quote failures receive one repair attempt, and persistent failures return an error instead of silently switching to extractive output. An explicit extractive mode remains available to evaluation workflows.
6. The API returns retrieval records, passage evidence, generation metadata, and validation details. The UI presents the results for review; the output is not a substitute for checking the full judgment and its later treatment.

## Issue extraction boundary

`POST /api/extract-issues` has a separate request containing only case title and petitioner/respondent arguments. The issue-only Qwen3-8B adapter cannot receive court reasoning, findings, conclusions, or generated research answers through this interface. Its response is a strictly validated list of suggested issues marked for review. A user must edit or accept suggestions before they enter the existing `legal_issues` field. If no configured provider or weights exist, the route reports unavailable and leaves manual searching usable. The adapter must never replace or attach to the full-answer model.

## Data and retrieval path

The offline pipeline in `src/agentic_law_data/` produces normalized case records, extracted page text, chunks and sentences with provenance, split/benchmark artifacts, and graph exports. Indian Kanoon document IDs are preserved as strings. Citation direction is citing case to cited resource; `cited_by` observations are reversed during graph construction. Resources that are not known cases remain typed as external/uncertain references.

The app can load the runtime artifact bundle from `data/processed/`, `vector_store/`, and an optional full-text CSV configured by `LEGAL_AI_CORPUS_FILE`. `GET /health` describes components that loaded in this process. Missing dense dependencies or artifacts should be reported and lead to the documented lexical fallback. Startup fails when no real corpus is available.

## Component boundary and evidence

| Layer | Owns | Does not establish |
|---|---|---|
| Dataset pipeline | Identity, provenance, normalization, text extraction, graph construction, temporal splits | Complete text coverage, exhaustive citations, or legal correctness |
| Retrieval | Candidate case/passage ranking and evidence provenance | That top results are legally relevant or exhaustive |
| Citation graph | Reported reference links and bounded expansion | Judicial reliance, binding status, or authority hierarchy |
| Full-answer generation | Draft comparisons tied to retrieved passages | Correctness merely because a quote is present |
| Issue extraction | Candidate issue strings derived only from party arguments | Legal issue truth, complete issue coverage, or research conclusions |
| Classification training | Rhetorical-role baseline experiments | App predictions until a trained artifact and serving path are deliberately added |

Evaluate data quality, retrieval, classification, issue extraction, generation, and end-to-end behavior separately. A retrieval change must not be reported as a generation improvement, and the issue-only adapter is not an answer model.
