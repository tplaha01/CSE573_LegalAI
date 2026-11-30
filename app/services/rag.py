import os
from datetime import date
from datetime import datetime, timezone
from uuid import uuid4

from app.schemas import (
    CaseAnalysisRequest,
    CaseAnalysisResponse,
    Citation,
    PrecedentResult,
)

from app.services.query_builder import LegalQueryBuilder
from app.services.retriever import Retriever
from app.services.llm import GroundedLLM, InvalidModelResponse, MAX_OUTPUT_TOKENS, PROMPT_VERSION
from app.services.graph_rag import GraphRAGService


class GenerationUnavailable(RuntimeError):
    """The configured answer model could not be reached for this request."""


class GenerationValidationFailed(RuntimeError):
    """The model response failed grounding validation, including a repair retry."""


class RAGService:

    def __init__(
        self,
        retriever: Retriever,
        graph_rag: GraphRAGService | None = None,
    ):
        self.retriever = retriever
        self.graph_rag = graph_rag or GraphRAGService()
        self.query_builder = LegalQueryBuilder()
        self.llm = GroundedLLM()
        self.include_court_comparison = os.getenv(
            "LEGAL_AI_ENABLE_COURT_COMPARISON", "false"
        ).strip().lower() in {"1", "true", "yes"}

    def analyze(
        self,
        request: CaseAnalysisRequest,
    ) -> CaseAnalysisResponse:

        run_id = uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        retrieval_method = getattr(self.retriever, "retrieval_mode", self.retriever.__class__.__name__.replace("Retriever", "").lower())
        query_request = request.model_copy(deep=True)
        record = getattr(self.retriever, "records", {}).get(str(request.query_doc_id or "").replace("case_", ""))
        if record:
            # Do not auto-feed stored facts/issues: dataset samples may contain
            # court-authored analysis or annotation text. Only fill missing
            # party-attributed arguments, and preserve all user-supplied fields.
            query_request.petitioner_arguments = (
                request.petitioner_arguments or record.get("petitioners_arguments", "") or ""
            )
            query_request.respondent_arguments = (
                request.respondent_arguments or record.get("respondents_arguments", "") or ""
            )
            query_request.query_date = (
                request.query_date
                or self._date_from_title(record.get("title", ""))
                or date.today().isoformat()
            )
        elif not query_request.query_date:
            # Current-law research defaults to today's date; users can set a
            # historical date explicitly for time-bounded research.
            query_request.query_date = date.today().isoformat()
        legal_query = self.query_builder.build(query_request)

        passages = self.retriever.retrieve(
            query=legal_query,
            top_k=request.top_k,
        )

        graph_candidates = []
        if request.use_graph and self.graph_rag.graph is not None and passages:
            graph_candidates = self.graph_rag.expand(
                passages, query_date=query_request.query_date,
                query_doc_id=query_request.query_doc_id,
            )
            graph_doc_ids = {candidate.doc_id for candidate in graph_candidates}
            graph_passages = self.retriever.retrieve_for_doc_ids(
                legal_query, graph_doc_ids, top_k_per_doc=1
            ) if graph_doc_ids and hasattr(self.retriever, "retrieve_for_doc_ids") else []
            evidence_doc_ids = {passage.doc_id for passage in graph_passages}
            by_doc = {candidate.doc_id: candidate for candidate in graph_candidates}
            graph_candidates = [candidate.model_copy(update={
                "has_passage_evidence": candidate.doc_id in evidence_doc_ids,
                "provenance": candidate.provenance + (["supporting judgment passage retrieved"] if candidate.doc_id in evidence_doc_ids else ["no supporting judgment passage retrieved"]),
            }) for candidate in graph_candidates]
            already_retrieved = {passage.doc_id for passage in passages}
            for rank, passage in enumerate(graph_passages, 1):
                if passage.doc_id in already_retrieved or passage.doc_id not in by_doc:
                    continue
                candidate = by_doc[passage.doc_id]
                passage = passage.model_copy(update={
                    "graph_score": 1.0 / max(candidate.graph_distance, 1),
                    "combined_score": (passage.combined_score or 0.0) + 0.001 / rank,
                    "relevance_reasons": list(dict.fromkeys(passage.relevance_reasons + [
                        "Found through a derived citation-graph edge; the edge does not establish judicial reliance"
                    ])),
                })
                passages.append(passage)
                already_retrieved.add(passage.doc_id)
            passages = sorted(passages, key=lambda item: item.combined_score or 0.0, reverse=True)[:request.top_k]

        selected_doc_ids = {p.doc_id for p in passages}
        if selected_doc_ids and hasattr(self.retriever, "retrieve_case_context"):
            targeted_contexts = (
                ("facts and procedural context", "material facts background procedural history pleadings evidence trial court findings possession parties"),
                ("outcome and disposition", "court outcome judgment order decree appeal allowed dismissed affirmed reversed remanded relief findings"),
            )
            known_chunks = {p.chunk_id for p in passages}
            for label, terms in targeted_contexts:
                context_query = legal_query.model_copy(update={
                    "full_query": f"{legal_query.full_query}\n{terms}".strip(),
                    "facts_query": "", "issues_query": "", "arguments_query": "",
                    "evidence_query": "", "statutes_query": "", "question_query": "",
                    "case_context_query": f"{legal_query.case_context_query} {terms}".strip(),
                })
                candidates = self.retriever.retrieve_case_context(context_query, selected_doc_ids, top_k_per_doc=2)
                already_by_case = set()
                for candidate in candidates:
                    if candidate.chunk_id in known_chunks or candidate.doc_id in already_by_case:
                        continue
                    passages.append(candidate.model_copy(update={
                        "relevance_reasons": list(dict.fromkeys(candidate.relevance_reasons + [f"Retrieved for {label}"]))
                    }))
                    known_chunks.add(candidate.chunk_id)
                    already_by_case.add(candidate.doc_id)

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
                retrieval_mode=getattr(self.retriever, "retrieval_mode", self.retriever.__class__.__name__.replace("Retriever", "").lower()),
                warnings=["No passages matched, so no evidence-grounded AI comparison was generated. Try adding a more specific fact, legal issue, or research phrase."],
                run_metadata={
                    "run_id": run_id,
                    "created_at_utc": created_at,
                    "adapter": "not-integrated",
                    "retrieval": retrieval_method,
                    "retrieval_config": {"algorithm": "BM25", "k1": 1.2, "b": 0.75, "primary_passages_per_case": 1, "targeted_context_passages_per_case": 2},
                    "corpus_kind": getattr(self.retriever, "corpus_kind", "unknown"),
                    "corpus_sha256": getattr(self.retriever, "corpus_sha256", None),
                    "query_date": query_request.query_date,
                    "query_doc_id": query_request.query_doc_id,
                    "top_k": request.top_k,
                    "generation_mode": "none",
                    "claim_anchor_validation": "not-run",
                    "comparison_field_validation": "not-run",
                    "human_support_review": "not-reviewed",
                },
                court_comparison=(
                    self._court_text(record)
                    if record and self.include_court_comparison
                    else None
                ),
            )

        citations = []

        precedents = []

        for index, passage in enumerate(
            passages,
            start=1,
        ):

            passage = passage.model_copy(update={"citation_id": index})
            passages[index - 1] = passage

            citations.append(
                Citation(
                    citation_id=index,
                    chunk_id=passage.chunk_id,
                    doc_id=passage.doc_id,
                    case_name=passage.case_name,
                    source_url=passage.source_url,
                    page=passage.page,
                    section=passage.section,
                    supporting_text=passage.text,
                )
            )

            existing = next((item for item in precedents if item.doc_id == passage.doc_id), None)
            if existing:
                existing.passages.append(passage)
                existing.reasons = list(dict.fromkeys(existing.reasons + passage.relevance_reasons))
            else:
                precedents.append(PrecedentResult(
                    doc_id=passage.doc_id,
                    case_name=passage.case_name,
                    source_url=passage.source_url,
                    score=passage.combined_score,
                    reasons=passage.relevance_reasons,
                    passages=[passage],
                ))

        analysis_lines = [
            "Retrieved evidence (extractive mode; no LLM-generated legal conclusion):",
            "",
        ]

        for citation in citations:

            analysis_lines.append(
                f"[{citation.citation_id}] "
                f"{citation.case_name}"
            )

            if citation.chunk_id:
                analysis_lines.append(
                    f"Why relevant: {next((p.relevance_reasons for p in passages if p.chunk_id == citation.chunk_id), [])}"
                )

            analysis_lines.append(
                citation.supporting_text
            )

            analysis_lines.append("")

        warnings = ["Results combine lexical and semantic retrieval where available. Review each cited passage and full judgment, including later treatment."]
        if request.use_graph and self.graph_rag.graph is not None:
            warnings.append("Citation-graph links are derived reference matches; they show reported citation or mention, not proof a court relied on that authority.")
        analysis = "\n".join(analysis_lines)
        retrieval_mode = getattr(self.retriever, "retrieval_mode", self.retriever.__class__.__name__.replace("Retriever", "").lower())
        generation_mode = "extractive"
        raw_model_output = None
        claim_anchor_validation = "not-requested" if not request.use_llm else "not-run"
        provider_metadata = {}
        generation_attempts = 0
        if request.use_llm and not self.llm.configured:
            raise GenerationUnavailable("AI comparison generation is required, but no model API key is configured.")
        if request.use_llm and not self.llm.available:
            raise GenerationUnavailable("AI comparison generation is required, but the model client is unavailable.")
        if request.use_llm:
            repair_feedback = None
            generated = None
            try:
                query_payload = {
                    "facts": query_request.facts,
                    "legal_issues": query_request.legal_issues,
                    "petitioner_arguments": query_request.petitioner_arguments,
                    "respondent_arguments": query_request.respondent_arguments,
                    "evidence": query_request.evidence,
                    "statutes": query_request.statutes,
                    "question": query_request.question,
                }
                evidence_payload = [p.model_dump() for p in passages]
                for attempt in range(2):
                    generation_attempts += 1
                    try:
                        if repair_feedback:
                            generated = self.llm.answer(query_payload, evidence_payload, repair_feedback=repair_feedback)
                        else:
                            generated = self.llm.answer(query_payload, evidence_payload)
                        break
                    except InvalidModelResponse as exc:
                        if attempt == 1:
                            raise GenerationValidationFailed(
                                "AI comparison generation failed quote or schema validation after one repair attempt. Please retry the search."
                            ) from exc
                        repair_feedback = str(exc)
                if generated is None:
                    raise GenerationUnavailable("The AI model returned no comparison. Please retry the search.")
            except GenerationValidationFailed:
                raise
            except Exception as exc:
                raise GenerationUnavailable(
                    "The AI model could not complete this comparison. Check the configured endpoint and retry."
                ) from exc
            analysis = generated.text
            raw_model_output = generated.raw_output
            provider_metadata = dict(generated.provider_metadata or {})
            provider_metadata["generation_attempts"] = generation_attempts
            generation_mode = "llm"
            claim_anchor_validation = "passed"
            warnings.append(
                "AI comparison notes are drafts. Quote matching confirms only that excerpts appear in the cited passages; review the full judgment to assess their legal significance and current treatment."
            )
        return CaseAnalysisResponse(
            analysis=analysis,
            precedents=precedents,
            citations=citations,
            graph_candidates=graph_candidates,
            retrieval_mode=retrieval_mode,
            warnings=warnings,
            court_comparison=(
                self._court_text(record)
                if record and self.include_court_comparison
                else None
            ),
            generation_mode=generation_mode,
            run_metadata={
                "run_id": run_id,
                "created_at_utc": created_at,
                "model": self.llm.model if request.use_llm and self.llm.configured else None,
                "adapter": "not-integrated",
                "prompt_version": PROMPT_VERSION if request.use_llm else None,
                "max_output_tokens": MAX_OUTPUT_TOKENS if request.use_llm else None,
                "retrieval": retrieval_method,
                "retrieval_config": {
                    "algorithm": retrieval_mode,
                    "rank_fusion": "reciprocal_rank_fusion" if self.retriever.__class__.__name__ == "HybridRetriever" else None,
                    "graph_expansion": bool(request.use_graph and self.graph_rag.graph is not None),
                    "primary_passages_per_case": 1,
                    "targeted_context_passages_per_case": 2,
                },
                "corpus_kind": getattr(self.retriever, "corpus_kind", "unknown"),
                "corpus_sha256": getattr(self.retriever, "corpus_sha256", None),
                "query_date": query_request.query_date,
                "query_doc_id": query_request.query_doc_id,
                "top_k": request.top_k,
                "generation_mode": generation_mode,
                "claim_anchor_validation": claim_anchor_validation,
                "comparison_field_validation": claim_anchor_validation,
                "provider_metadata": provider_metadata,
                "generation_attempts": generation_attempts,
                "human_support_review": "not-reviewed",
            },
            raw_model_output=raw_model_output if request.include_raw_output else None,
            case_comparisons=getattr(generated, "case_comparisons", []) if generation_mode == "llm" else [],
        )

    @staticmethod
    def _date_from_title(title):
        from app.services.dataset_retriever import _decision_date
        found = _decision_date(title)
        return found.isoformat() if found else None

    @staticmethod
    def _court_text(record):
        parts = [record.get(key, "").strip() for key in ("analysis_of_the_law", "courts_reasoning", "conclusion") if isinstance(record.get(key), str) and record.get(key).strip()]
        return "\n\n".join(parts) or None
