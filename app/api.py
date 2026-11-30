from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import (
    CaseAnalysisRequest,
    CaseAnalysisResponse,
)

from app.services.citation_validator import (
    validate_citations,
)

from app.services.mock_retriever import (
    MockRetriever,
)

from app.services.rag import RAGService
from app.services.graph_rag import GraphRAGService


def _build_runtime_services():
    """Prefer Jhon's artifacts, with an explicit mock fallback for local dev."""
    root = Path(__file__).resolve().parent.parent
    import os
    index_path = Path(os.environ.get("LEGALAI_DENSE_INDEX", root / "vector_store" / "inlegalbert_faiss.index"))
    metadata_path = Path(os.environ.get("LEGALAI_DENSE_METADATA", root / "vector_store" / "chunk_metadata.json"))
    local_model = root / "vector_store" / "inlegalbert_model"
    model_name = os.environ.get("LEGALAI_DENSE_MODEL", str(local_model) if local_model.is_dir() else "law-ai/InLegalBERT")
    manifest_path = index_path.parent / "index_manifest.json"
    manifest_length = 256
    if manifest_path.is_file():
        try:
            import json
            manifest_length = int(json.loads(manifest_path.read_text(encoding="utf-8")).get("max_length", 256))
        except (ValueError, OSError, json.JSONDecodeError):
            pass
    max_length = int(os.environ.get("LEGALAI_DENSE_MAX_LENGTH", str(manifest_length)))
    cases_path = root / "data" / "processed" / "cases.jsonl"

    retriever_status = "mock-logic-aware"
    try:
        from app.services.dense_retriever import DenseRetriever
        if index_path.is_file() and metadata_path.is_file():
            retriever = DenseRetriever(
                index_path, metadata_path, model_name=model_name,
                cases_path=cases_path, max_length=max_length,
            )
            retriever_status = retriever.retrieval_mode
        else:
            from app.services.bm25_retriever import BM25Retriever
            chunks_path = root / "data" / "processed" / "chunks.jsonl"
            if chunks_path.is_file():
                retriever = BM25Retriever(chunks_path, cases_path=cases_path)
                retriever_status = retriever.retrieval_mode
            else:
                retriever = MockRetriever()
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        retriever = MockRetriever()
        retriever_status = f"mock-logic-aware (dense unavailable: {exc})"

    graph = None
    graph_dir = Path(os.environ.get("LEGALAI_GRAPH_DIR", root / "data" / "processed" / "graph"))
    if (graph_dir / "graph.json").is_file():
        import sys
        sys.path.insert(0, str(root / "src"))
        from agentic_law_data.graph import Graph
        graph = Graph.from_directory(graph_dir)
    return retriever, GraphRAGService(graph), retriever_status, graph_dir


app = FastAPI(
    title="Agentic Law API",
    description=(
        "Logic-aware precedent retrieval and "
        "evidence-grounded legal research prototype."
    ),
    version="0.2.0",
)


retriever, graph_rag, retrieval_status, graph_dir = _build_runtime_services()
rag_service = RAGService(retriever=retriever, graph_rag=graph_rag)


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

    return {
        "status": "ok",
        "version": "0.2.0",
        "retrieval": retrieval_status,
        "graph": "configured" if graph_rag.graph is not None else f"not configured ({graph_dir})",
    }


@app.post(
    "/api/analyze",
    response_model=CaseAnalysisResponse,
)
def analyze(
    request: CaseAnalysisRequest,
):

    response = rag_service.analyze(
        request
    )

    valid = validate_citations(
        response.citations,
        response.precedents,
    )

    if not valid:

        raise RuntimeError(
            "Citation validation failed."
        )

    return response
