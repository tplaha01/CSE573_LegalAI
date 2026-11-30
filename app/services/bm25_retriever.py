"""Dependency-light BM25 retriever over the pipeline's processed chunks."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Iterable

from app.schemas import LegalQuery, Passage
from app.services.retriever import Retriever
from app.services.query_terms import query_term_weights


TOKEN = re.compile(r"[a-z0-9]+")


class BM25Retriever(Retriever):
    retrieval_mode = "bm25-processed-chunks"

    def __init__(self, chunks_path: str | Path, cases_path: str | Path | None = None, *, query_mode: str = "field_weighted"):
        self.chunks_path = Path(chunks_path)
        if not self.chunks_path.is_file():
            raise FileNotFoundError(f"Processed chunks not found: {self.chunks_path}")
        self.rows = self._read_jsonl(self.chunks_path)
        if not self.rows:
            raise ValueError(f"Processed chunks are empty: {self.chunks_path}")
        self.cases = self._read_cases(Path(cases_path) if cases_path else None)
        self.query_mode = query_mode
        self.lengths = []
        self.doc_frequency = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.row_doc_ids = []
        self.case_indexes: dict[str, list[int]] = {}
        for index, row in enumerate(self.rows):
            counts = Counter(self._tokens(row.get("text", "")))
            self.lengths.append(sum(counts.values()))
            self.doc_frequency.update(counts.keys())
            for token, frequency in counts.items():
                self.postings.setdefault(token, []).append((index, frequency))
            doc_id = str(row.get("doc_id", ""))
            self.row_doc_ids.append(doc_id)
            if doc_id:
                self.case_indexes.setdefault(doc_id, []).append(index)
        self.avgdl = sum(self.lengths) / max(len(self.lengths), 1)
        self.k1 = 1.5
        self.b = 0.75

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict]:
        with path.open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]

    @staticmethod
    def _read_cases(path: Path | None) -> dict[str, dict]:
        if not path or not path.is_file():
            return {}
        return {str(row["doc_id"]): row for row in BM25Retriever._read_jsonl(path)}

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return TOKEN.findall(str(text).lower())

    def _retrieve_indexes(
        self,
        query: LegalQuery,
        indexes: Iterable[int] | None,
        top_k: int,
        doc_ids: set[str] | None = None,
        max_per_case: int = 1,
    ) -> list[Passage]:
        query_terms = query_term_weights(query, mode=self.query_mode)
        if not query_terms:
            return []
        allowed_indexes = set(indexes) if indexes is not None else None
        scores: dict[int, float] = {}
        total = len(self.rows)
        for token, query_weight in query_terms.items():
            postings = self.postings.get(token)
            if not postings:
                continue
            df = self.doc_frequency[token]
            idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
            for index, frequency in postings:
                if allowed_indexes is not None and index not in allowed_indexes:
                    continue
                if doc_ids is not None and self.row_doc_ids[index] not in doc_ids:
                    continue
                normalization = 1 - self.b + self.b * self.lengths[index] / max(self.avgdl, 1)
                score = query_weight * idf * frequency * (self.k1 + 1) / (
                    frequency + self.k1 * normalization
                )
                scores[index] = scores.get(index, 0.0) + score

        cutoff = date.fromisoformat(query.query_date) if query.query_date else None
        ranked_by_case: dict[str, list[tuple[float, int]]] = {}
        for index, score in scores.items():
            if score <= 0:
                continue
            row = self.rows[index]
            doc_id = self.row_doc_ids[index]
            case = self.cases.get(doc_id, {})
            if not doc_id or doc_id == str(query.query_doc_id or ""):
                continue
            if cutoff:
                case_date = case.get("decision_date")
                if not case_date or case.get("metadata_conflicts"):
                    continue
                try:
                    if date.fromisoformat(str(case_date)) >= cutoff:
                        continue
                except ValueError:
                    continue
            text = str(row.get("text", "")).strip()
            if not text:
                continue
            ranked_by_case.setdefault(doc_id, []).append((score, index))

        selected = []
        for doc_id, ranked in ranked_by_case.items():
            selected.extend((doc_id, pair) for pair in sorted(ranked, reverse=True)[:max(1, max_per_case)])
        ranked_cases = sorted(selected, key=lambda item: item[1], reverse=True)
        results = []
        for doc_id, (score, index) in ranked_cases[:top_k]:
            row = self.rows[index]
            case = self.cases.get(doc_id, {})
            text = str(row.get("text", "")).strip()
            results.append(Passage(
                chunk_id=str(row.get("chunk_id") or f"bm25-{index}"),
                doc_id=doc_id,
                case_name=str(row.get("case_name") or case.get("case_name") or f"Document {doc_id}"),
                source_url=case.get("url") or f"https://indiankanoon.org/doc/{doc_id}/",
                decision_date=case.get("decision_date"),
                decision_date_source=case.get("date_source"),
                page=self._int_or_none(row.get("page", row.get("page_start"))),
                section=row.get("section") or None,
                text=text,
                lexical_score=float(score),
                combined_score=float(score),
                relevance_reasons=["BM25 lexical similarity over processed judgment chunks"],
            ))
            if len(results) >= top_k:
                break
        return results

    def retrieve(self, query: LegalQuery, top_k: int = 5) -> list[Passage]:
        return self._retrieve_indexes(query, None, top_k)

    def retrieve_for_doc_ids(self, query: LegalQuery, doc_ids: set[str], top_k_per_doc: int = 2) -> list[Passage]:
        indexes = [index for doc_id in doc_ids for index in self.case_indexes.get(doc_id, [])]
        passages = self._retrieve_indexes(query, indexes, len(doc_ids) * top_k_per_doc, doc_ids, max_per_case=top_k_per_doc)
        for passage in passages:
            passage.relevance_reasons.append("Retrieved after citation-graph expansion")
        return passages

    def retrieve_case_context(self, query: LegalQuery, doc_ids: set[str], top_k_per_doc: int = 1) -> list[Passage]:
        return self.retrieve_for_doc_ids(query, doc_ids, top_k_per_doc)

    @staticmethod
    def _int_or_none(value):
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None
