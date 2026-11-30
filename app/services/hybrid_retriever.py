"""Reciprocal-rank fusion of the team's BM25 and InLegalBERT retrievers."""
from __future__ import annotations

import hashlib

from app.schemas import LegalQuery, Passage
from app.services.bm25_retriever import BM25Retriever
from app.services.dense_retriever import DenseRetriever
from app.services.retriever import Retriever


class HybridRetriever(Retriever):
    retrieval_mode = "hybrid-bm25-inlegalbert-fulltext-rrf"

    def __init__(self, lexical: BM25Retriever | None, dense: DenseRetriever | None, full_text: Retriever | None = None, *, rrf_k: int = 60):
        if not any((lexical, dense, full_text)):
            raise ValueError("Hybrid retrieval requires at least one active retriever")
        self.lexical = lexical
        self.dense = dense
        self.full_text = full_text
        self.rrf_k = rrf_k
        self.records = (lexical.cases if lexical else getattr(full_text, "records", {}))
        self.corpus_kind = "processed_chunks_plus_full_judgment_text"
        self.source_path = str(lexical.chunks_path) if lexical else getattr(full_text, "source_path", None)
        digest = hashlib.sha256()
        if lexical:
            with lexical.chunks_path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
        if full_text and getattr(full_text, "corpus_sha256", None):
            digest.update(full_text.corpus_sha256.encode("ascii"))
        self.corpus_sha256 = digest.hexdigest()

    def _fuse(self, result_sets: list[tuple[str, list[Passage]]], top_k: int) -> list[Passage]:
        fused: dict[str, dict] = {}
        for component, passages in result_sets:
            for rank, passage in enumerate(passages, 1):
                key = passage.doc_id
                slot = fused.setdefault(key, {"passage": passage, "score": 0.0, "reasons": [], "lexical": [], "semantic": [], "passage_priority": -1})
                slot["score"] += 1.0 / (self.rrf_k + rank)
                slot["reasons"].extend(passage.relevance_reasons)
                if component in {"BM25 chunks", "Full-text BM25"}:
                    if passage.lexical_score is not None:
                        slot["lexical"].append(passage.lexical_score)
                else:
                    if passage.semantic_score is not None:
                        slot["semantic"].append(passage.semantic_score)
                priority = {"BM25 chunks": 3, "InLegalBERT": 2, "Full-text BM25": 1}.get(component, 0)
                if priority > slot["passage_priority"]:
                    slot["passage"] = passage
                    slot["passage_priority"] = priority

        ranked = sorted(fused.values(), key=lambda item: item["score"], reverse=True)
        output = []
        for item in ranked[:top_k]:
            passage = item["passage"]
            reasons = list(dict.fromkeys(item["reasons"]))
            components = []
            if item["lexical"]:
                components.append("BM25 lexical")
            if item["semantic"]:
                components.append("InLegalBERT")
            reasons.append("Hybrid rank fusion: " + " + ".join(components or ["retrieval"]))
            output.append(passage.model_copy(update={
                "lexical_score": max(item["lexical"]) if item["lexical"] else None,
                "semantic_score": max(item["semantic"]) if item["semantic"] else None,
                "combined_score": round(item["score"], 8),
                "relevance_reasons": reasons,
            }))
        return output

    def retrieve(self, query: LegalQuery, top_k: int = 5) -> list[Passage]:
        pool_size = max(top_k * 4, top_k)
        result_sets = []
        if self.lexical:
            result_sets.append(("BM25 chunks", self.lexical.retrieve(query, pool_size)))
        if self.dense:
            result_sets.append(("InLegalBERT", self.dense.retrieve(query, pool_size)))
        if self.full_text:
            result_sets.append(("Full-text BM25", self.full_text.retrieve(query, pool_size)))
        return self._fuse(result_sets, top_k)

    def retrieve_for_doc_ids(self, query: LegalQuery, doc_ids: set[str], top_k_per_doc: int = 1) -> list[Passage]:
        result_sets = []
        if self.lexical:
            result_sets.append(("BM25 chunks", self.lexical.retrieve_for_doc_ids(query, doc_ids, top_k_per_doc)))
        if self.dense:
            result_sets.append(("InLegalBERT", self.dense.retrieve_for_doc_ids(query, doc_ids, top_k_per_doc)))
        if self.full_text and hasattr(self.full_text, "retrieve_for_doc_ids"):
            result_sets.append(("Full-text BM25", self.full_text.retrieve_for_doc_ids(query, doc_ids, top_k_per_doc)))
        return self._fuse(result_sets, len(doc_ids))

    def retrieve_case_context(self, query: LegalQuery, doc_ids: set[str], top_k_per_doc: int = 1) -> list[Passage]:
        """Retrieve multiple distinct passages for already-ranked cases.

        Prefer full judgment text for case facts and disposition; processed
        chunks and dense passages are fallbacks when full text is unavailable.
        """
        gathered = []
        for retriever in (self.full_text, self.lexical, self.dense):
            if not retriever:
                continue
            if hasattr(retriever, "retrieve_case_context"):
                gathered.extend(retriever.retrieve_case_context(query, doc_ids, top_k_per_doc))
            elif hasattr(retriever, "retrieve_for_doc_ids"):
                gathered.extend(retriever.retrieve_for_doc_ids(query, doc_ids, top_k_per_doc))
        selected, seen_chunks, counts = [], set(), {}
        for passage in gathered:
            if passage.doc_id not in doc_ids or passage.chunk_id in seen_chunks:
                continue
            if counts.get(passage.doc_id, 0) >= top_k_per_doc:
                continue
            selected.append(passage)
            seen_chunks.add(passage.chunk_id)
            counts[passage.doc_id] = counts.get(passage.doc_id, 0) + 1
        return selected
