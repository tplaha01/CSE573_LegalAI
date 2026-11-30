"""Citation-graph orchestration for evidence-aware retrieval.

The graph supplies discovery provenance only. A candidate is never promoted to
RAG evidence merely because an edge exists.
"""
from collections import defaultdict
from typing import Any, Iterable

from app.schemas import GraphCandidate, Passage


class CitationGraphAdapter:
    """Small interface implemented by the real offline graph or a test fake."""

    def expand(self, seed_ids: Iterable[str], **kwargs: Any) -> list[dict]:
        raise NotImplementedError


class GraphRAGService:
    def __init__(self, graph: CitationGraphAdapter | None = None, *, hops: int = 1):
        self.graph = graph
        self.hops = hops

    def expand(self, passages: list[Passage], *, query_date: str | None = None, query_doc_id: str | None = None) -> list[GraphCandidate]:
        if self.graph is None or not passages:
            return []

        seeds = sorted({passage.doc_id for passage in passages})
        raw_candidates = self.graph.expand(
            seeds,
            direction="both",
            hops=self.hops,
            case_only=True,
            require_text=False,
            as_of_date=query_date,
            exclude_ids=seeds + ([str(query_doc_id)] if query_doc_id else []),
            max_nodes=100,
        )

        by_doc: dict[str, dict] = {}
        seed_ids_by_doc: dict[str, set[str]] = defaultdict(set)
        for raw in raw_candidates:
            doc_id = str(raw["doc_id"])
            if doc_id in seeds:
                continue
            item = by_doc.setdefault(doc_id, raw)
            item["hop"] = min(int(item.get("hop", 1)), int(raw.get("hop", 1)))
            source = raw.get("source_seed_id") or raw.get("source_id")
            if source:
                seed_ids_by_doc[doc_id].add(str(source))

        candidates = []
        for doc_id in sorted(by_doc, key=lambda value: (int(value) if value.isdigit() else 0, value)):
            raw = by_doc[doc_id]
            candidates.append(GraphCandidate(
                doc_id=doc_id,
                case_name=raw.get("case_name") or raw.get("title") or None,
                source_url=raw.get("url"),
                relationship=raw.get("relationship", "CITES"),
                source_seed_ids=sorted(seed_ids_by_doc[doc_id] or set(seeds)),
                graph_distance=int(raw.get("hop", 1)),
                has_passage_evidence=False,
                metadata_verified=raw.get("metadata_verified"),
                has_text=raw.get("has_text"),
                provenance=["citation graph expansion", "passage evidence not retrieved"],
            ))
        return candidates
