from app.schemas import (
    CaseAnalysisRequest,
    CaseAnalysisResponse,
    Citation,
    PrecedentResult,
)

from app.services.graph_rag import GraphRAGService
from app.services.query_builder import LegalQueryBuilder
from app.services.retriever import Retriever


class RAGService:

    def __init__(
        self,
        retriever: Retriever,
        graph_rag: GraphRAGService | None = None,
    ):
        self.retriever = retriever
        self.query_builder = LegalQueryBuilder()
        self.graph_rag = graph_rag or GraphRAGService()

    def analyze(
        self,
        request: CaseAnalysisRequest,
    ) -> CaseAnalysisResponse:

        legal_query = self.query_builder.build(
            request
        )

        passages = self.retriever.retrieve(
            query=legal_query,
            top_k=request.top_k,
        )

        graph_candidates = self.graph_rag.expand(passages) if request.use_graph else []
        graph_passages = []
        if graph_candidates and hasattr(self.retriever, "retrieve_for_doc_ids"):
            graph_doc_ids = {candidate.doc_id for candidate in graph_candidates}
            graph_passages = self.retriever.retrieve_for_doc_ids(
                legal_query, graph_doc_ids, top_k_per_doc=2
            )
            evidence_ids = {passage.doc_id for passage in graph_passages}
            graph_candidates = [candidate.model_copy(update={
                "has_passage_evidence": candidate.doc_id in evidence_ids,
                "provenance": candidate.provenance + (["supporting passage retrieved"] if candidate.doc_id in evidence_ids else []),
            }) for candidate in graph_candidates]
            passages = passages + graph_passages

        if not passages:

            return CaseAnalysisResponse(
                analysis=(
                    "No sufficiently relevant precedent "
                    "was retrieved for the supplied case "
                    "material."
                ),
                precedents=[],
                citations=[],
                graph_candidates=graph_candidates,
                retrieval_mode=self.retriever.retrieval_mode,
            )

        citations = []

        precedents_by_doc = {}

        for index, passage in enumerate(
            passages,
            start=1,
        ):

            citations.append(
                Citation(
                    citation_id=index,
                    chunk_id=passage.chunk_id,
                    doc_id=passage.doc_id,
                    case_name=passage.case_name,
                    page=passage.page,
                    section=passage.section,
                    supporting_text=passage.text,
                )
            )

            precedent = precedents_by_doc.setdefault(passage.doc_id, PrecedentResult(
                doc_id=passage.doc_id, case_name=passage.case_name,
                score=passage.combined_score, reasons=passage.relevance_reasons,
                passages=[]))
            precedent.passages.append(passage)
            precedent.score = max(precedent.score or 0, passage.combined_score or 0)
            precedent.reasons = list(dict.fromkeys(precedent.reasons + passage.relevance_reasons))

        precedents = list(precedents_by_doc.values())

        analysis_lines = [
            (
                "Prototype analysis based only on "
                "retrieved supporting passages."
            ),
            "",
        ]

        for citation, precedent in zip(
            citations,
            precedents,
        ):

            reasons = ", ".join(
                precedent.reasons
            )

            analysis_lines.append(
                f"[{citation.citation_id}] "
                f"{citation.case_name}"
            )

            if reasons:
                analysis_lines.append(
                    f"Why relevant: {reasons}"
                )

            analysis_lines.append(
                citation.supporting_text
            )

            analysis_lines.append("")

        return CaseAnalysisResponse(
            analysis="\n".join(analysis_lines),
            precedents=precedents,
            citations=citations,
            graph_candidates=graph_candidates,
            retrieval_mode=self.retriever.retrieval_mode,
        )
