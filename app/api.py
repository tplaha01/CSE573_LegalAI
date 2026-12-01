from pathlib import Path
import os
from dotenv import load_dotenv

from fastapi import FastAPI
from fastapi import HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import (
    CaseAnalysisRequest,
    CaseAnalysisResponse,
    IssueExtractionRequest,
    IssueExtractionResponse,
)

from app.services.citation_validator import (
    validate_citations,
)

from app.services.dataset_retriever import configured_retriever
from app.services.bm25_retriever import BM25Retriever
from app.services.dense_retriever import DenseRetriever
from app.services.hybrid_retriever import HybridRetriever
from app.services.graph_rag import GraphRAGService

from app.services.rag import GenerationUnavailable, GenerationValidationFailed, RAGService
from app.services.llm import MAX_OUTPUT_TOKENS, PROMPT_VERSION
from app.services.issue_extractor import (
    IssueExtractionInvalidOutput,
    IssueExtractionUnavailable,
    build_issue_extraction_service,
)


def _build_runtime_services():
    """Load the teammate's processed BM25, dense, and citation-graph artifacts."""
    root = Path(__file__).resolve().parents[1]
    chunks_path = Path(os.getenv("LEGALAI_CHUNKS", root / "data" / "processed" / "chunks.jsonl"))
    cases_path = Path(os.getenv("LEGALAI_CASES", root / "data" / "processed" / "cases.jsonl"))
    index_path = Path(os.getenv("LEGALAI_DENSE_INDEX", root / "vector_store" / "inlegalbert_faiss.index"))
    metadata_path = Path(os.getenv("LEGALAI_DENSE_METADATA", root / "vector_store" / "chunk_metadata.json"))
    model_path = Path(os.getenv("LEGALAI_DENSE_MODEL", root / "vector_store" / "inlegalbert_model"))
    graph_dir = Path(os.getenv("LEGALAI_GRAPH_DIR", root / "data" / "processed" / "graph"))

    lexical = None
    dense = None
    graph = None
    component_errors = {}
    if chunks_path.is_file():
        try:
            lexical = BM25Retriever(chunks_path, cases_path=cases_path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            component_errors["lexical_bm25"] = str(exc)

    dense_enabled = os.getenv("LEGAL_AI_ENABLE_DENSE", "true").strip().lower() in {"1", "true", "yes"}
    if dense_enabled and index_path.is_file() and metadata_path.is_file():
        try:
            import json
            manifest_path = index_path.parent / "index_manifest.json"
            manifest_length = 64
            if manifest_path.is_file():
                manifest_length = int(json.loads(manifest_path.read_text(encoding="utf-8")).get("max_length", 64))
            dense = DenseRetriever(
                index_path, metadata_path,
                model_name=str(model_path if model_path.is_dir() else os.getenv("LEGALAI_DENSE_MODEL_ID", "law-ai/InLegalBERT")),
                cases_path=cases_path,
                max_length=int(os.getenv("LEGALAI_DENSE_MAX_LENGTH", str(manifest_length))),
            )
        except Exception as exc:
            component_errors["dense_inlegalbert"] = f"{type(exc).__name__}: {exc}"

    # Keep the full-text CSV as a third lexical source: the pipeline snapshot
    # contains extracted text for only a subset of the metadata cases.
    full_text = configured_retriever()
    if full_text is None:
        expected_corpus = root / "supreme_court_judgments-20261128T034915Z-1-003" / "supreme_court_judgments" / "dataset_land_dispute" / "case_years_with_text.csv"
        raise RuntimeError(
            "The full judgment-text corpus is required. Place the course dataset at "
            f"{expected_corpus} or set LEGAL_AI_CORPUS_FILE to its case_years_with_text.csv."
        )
    if sum(component is not None for component in (lexical, dense, full_text)) > 1:
        active_retriever = HybridRetriever(lexical, dense, full_text)
    else:
        active_retriever = lexical or dense or full_text

    if (graph_dir / "graph.json").is_file():
        try:
            try:
                from src.agentic_law_data.graph import Graph
            except ImportError:
                import sys
                sys.path.insert(0, str(root / "src"))
                from agentic_law_data.graph import Graph
            graph = Graph.from_directory(graph_dir)
        except Exception as exc:
            component_errors["citation_graph"] = f"{type(exc).__name__}: {exc}"
    graph_rag_service = GraphRAGService(graph)

    if active_retriever is None:
        raise RuntimeError("No judgment retriever could be initialized from the full-text corpus.")
    return active_retriever, graph_rag_service, component_errors


load_dotenv(Path(__file__).resolve().parents[1] / ".env")
issue_extraction_service = build_issue_extraction_service(Path(__file__).resolve().parents[1])

app = FastAPI(
    title="Legal AI",
    description=(
        "Precedent retrieval and evidence-grounded case comparison across "
        "Indian Supreme Court judgments."
    ),
    version="0.2.0",
)


retriever, graph_rag, retrieval_component_errors = _build_runtime_services()

rag_service = RAGService(
    retriever=retriever,
    graph_rag=graph_rag,
)


frontend_dir = (
    Path(__file__).parent
    / "frontend"
)


app.mount(
    "/static",
    StaticFiles(
        directory=frontend_dir,
    ),
    name="static",
)


@app.get("/")
def home():

    return FileResponse(
        frontend_dir / "index.html"
    )


@app.get("/health")
def health():

    full_text = getattr(retriever, "full_text", None)
    if full_text is None and getattr(retriever, "corpus_kind", None) == "judgment_text":
        full_text = retriever
    full_text_passages = getattr(full_text, "passages", []) if full_text else []
    full_text_case_ids = {passage.doc_id for passage in full_text_passages}
    full_text_source = getattr(full_text, "source_path", None) if full_text else None
    corpus_source = full_text_source or getattr(retriever, "source_path", None)

    return {
        "status": "ok",
        "version": "0.2.0",
        "retrieval": getattr(retriever, "retrieval_mode", retriever.__class__.__name__.replace("Retriever", "").lower()),
        "corpus_kind": getattr(retriever, "corpus_kind", "mock"),
        "corpus_source": Path(corpus_source).name if corpus_source else None,
        "full_text_corpus_source": Path(full_text_source).name if full_text_source else None,
        "full_text_corpus_documents": len(full_text_case_ids),
        "full_text_corpus_passages": len(full_text_passages),
        "corpus_passages": (
            len(getattr(retriever, "passages", getattr(retriever, "rows", [])))
            if not hasattr(retriever, "lexical") else
            len(retriever.lexical.rows if retriever.lexical else []) +
            len(retriever.full_text.passages if getattr(retriever, "full_text", None) else [])
        ),
        "corpus_sha256": getattr(retriever, "corpus_sha256", None),
        "corpus_date_conflicted_cases": getattr(retriever, "date_conflicted_cases", None),
        "corpus_undated_cases": getattr(retriever, "undated_cases", None),
        "generation": "llm-configured-unverified" if rag_service.llm.configured else "extractive-only",
        "configured_model": rag_service.llm.model if rag_service.llm.configured else None,
        "llm_configured": rag_service.llm.configured,
        "llm_client_installed": rag_service.llm.available,
        "fine_tuned_adapter": "not-integrated",
        "issue_extraction": issue_extraction_service.status(),
        "retrieval_components": {
            "bm25_lexical": bool(getattr(retriever, "lexical", None) is not None or getattr(retriever, "full_text", None) is not None or retriever.__class__.__name__ in {"BM25Retriever", "DatasetRetriever"}),
            "processed_chunk_bm25": bool(getattr(retriever, "lexical", None) is not None or retriever.__class__.__name__ == "BM25Retriever"),
            "full_text_bm25": bool(getattr(retriever, "full_text", None) is not None or retriever.__class__.__name__ == "DatasetRetriever"),
            "inlegalbert_faiss": bool(getattr(retriever, "dense", None) is not None or retriever.__class__.__name__ == "DenseRetriever"),
            "hybrid_rrf": retriever.__class__.__name__ == "HybridRetriever",
            "citation_graph": graph_rag.graph is not None,
        },
        "retrieval_component_errors": retrieval_component_errors,
        "graph": ({"status": "configured", "nodes": len(graph_rag.graph.nodes), "edges": sum(len(neighbors) for neighbors in graph_rag.graph.outgoing.values()), "edge_direction": "reported citation/mention; not proof of judicial reliance"} if graph_rag.graph is not None else "not-configured"),
        "prompt_version": PROMPT_VERSION,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
    }


@app.get("/api/extract-issues/status")
def issue_extraction_status():
    return issue_extraction_service.status()


@app.post("/api/extract-issues", response_model=IssueExtractionResponse)
def extract_issues(request: IssueExtractionRequest):
    try:
        return issue_extraction_service.extract(request)
    except IssueExtractionUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except IssueExtractionInvalidOutput as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        # Log the failure class and run metadata in the service, but keep local
        # paths, provider errors, and other internals out of the browser.
        raise HTTPException(
            status_code=502,
            detail="Issue suggestions could not be generated. Your form was not changed; enter issues manually or try again.",
        ) from exc


@app.post(
    "/api/analyze",
    response_model=CaseAnalysisResponse,
)
def analyze(
    request: CaseAnalysisRequest,
):

    try:
        response = rag_service.analyze(request)
    except GenerationUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GenerationValidationFailed as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    valid = validate_citations(
        response.citations,
        response.precedents,
    )

    if not valid:

        raise ValueError(
            "Citation validation failed."
        )

    response.run_metadata["citation_metadata_validation"] = "passed"

    return response
