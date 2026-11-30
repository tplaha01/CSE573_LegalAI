"""Dependency-light BM25 retriever over the pipeline's processed chunks."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from heapq import nlargest
from datetime import date
from pathlib import Path
from typing import Iterable

from app.schemas import LegalQuery, Passage
from app.services.retriever import Retriever
from app.services.query_terms import QUERY_STOPWORDS, query_term_weights


TOKEN = re.compile(r"[a-z0-9]+")


class BM25Retriever(Retriever):
    retrieval_mode = "bm25-processed-chunks"

    def __init__(self, chunks_path: str | Path, cases_path: str | Path | None = None, *, query_mode: str = "full_query", phrase_rerank: bool = True):
        self.chunks_path = Path(chunks_path)
        if not self.chunks_path.is_file():
            raise FileNotFoundError(f"Processed chunks not found: {self.chunks_path}")
        self.rows = self._read_jsonl(self.chunks_path)
        if not self.rows:
            raise ValueError(f"Processed chunks are empty: {self.chunks_path}")
        self.cases = self._read_cases(Path(cases_path) if cases_path else None)
        self.query_mode = query_mode
        self.phrase_rerank = phrase_rerank
        self.documents = [self._tokens(row.get("text", "")) for row in self.rows]
        self.lengths = [len(document) for document in self.documents]
        self.avgdl = sum(self.lengths) / max(len(self.lengths), 1)
        self.doc_frequency = Counter()
        for document in self.documents:
            self.doc_frequency.update(set(document))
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

    def _score(self, query_terms: dict[str, float], index: int) -> float:
        document = self.documents[index]
        counts = Counter(document)
        score = 0.0
        for token, query_weight in query_terms.items():
            frequency = counts.get(token, 0)
            if not frequency:
                continue
            df = self.doc_frequency.get(token, 0)
            idf = math.log(1 + (len(self.documents) - df + 0.5) / (df + 0.5))
            normalization = 1 - self.b + self.b * self.lengths[index] / max(self.avgdl, 1)
            score += query_weight * idf * frequency * (self.k1 + 1) / (frequency + self.k1 * normalization)
        return score

    def _retrieve_indexes(self, query: LegalQuery, indexes: Iterable[int], top_k: int) -> list[Passage]:
        query_terms = query_term_weights(query, mode=self.query_mode)
        if not query_terms:
            return []
        cutoff = date.fromisoformat(query.query_date) if query.query_date else None
        def eligible(i):
            doc_id = str(self.rows[i].get("doc_id", ""))
            if not doc_id or doc_id == str(query.query_doc_id or ""):
                return False
            case = self.cases.get(doc_id, {})
            if not cutoff:
                return True
            if case.get("metadata_conflicts"):
                return False
            try:
                return date.fromisoformat(str(case.get("decision_date"))) < cutoff
            except ValueError:
                return False

        ranked = sorted(((self._score(query_terms, i), i) for i in indexes if eligible(i)), reverse=True)
        if self.phrase_rerank:
            ranked = self._rank_phrases(query, ranked)
        results = []
        used_cases = set()
        for score, index in ranked:
            if score <= 0:
                continue
            row = self.rows[index]
            doc_id = str(row.get("doc_id", ""))
            case = self.cases.get(doc_id, {})
            if doc_id in used_cases:
                continue
            text = str(row.get("text", "")).strip()
            if not doc_id or not text:
                continue
            used_cases.add(doc_id)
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

    def _rank_phrases(self, query, ranked):
        # Reward sequences such as "adverse possession" and "section 54".
        # Stopword removal also matches "burden of proof" with "burden of the proof".
        weights = {}
        for field in query.full_query.splitlines():
            tokens = [t for t in self._tokens(field) if t not in QUERY_STOPWORDS]
            for pair in zip(tokens, tokens[1:]):
                df = max(self.doc_frequency[t] for t in pair)
                weights[pair] = math.log1p(len(self.rows) / (1 + df))
        boosted = []
        for score, i in ranked[:256]:
            tokens = [t for t in self.documents[i] if t not in QUERY_STOPWORDS]
            matches = weights.keys() & set(zip(tokens, tokens[1:]))
            bonus = sum(nlargest(6, (weights[pair] for pair in matches)))
            boosted.append((score + bonus, i))
        return sorted(boosted, reverse=True) + ranked[256:]

    def retrieve(self, query: LegalQuery, top_k: int = 5) -> list[Passage]:
        return self._retrieve_indexes(query, range(len(self.rows)), top_k)

    def retrieve_for_doc_ids(self, query: LegalQuery, doc_ids: set[str], top_k_per_doc: int = 2) -> list[Passage]:
        selected = []
        for doc_id in sorted(doc_ids):
            indexes = [i for i, row in enumerate(self.rows) if str(row.get("doc_id")) == doc_id]
            passages = self._retrieve_indexes(query, indexes, top_k_per_doc)
            for passage in passages:
                passage.relevance_reasons.append("Retrieved after citation-graph expansion")
            selected.extend(passages)
        return selected

    @staticmethod
    def _int_or_none(value):
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None
