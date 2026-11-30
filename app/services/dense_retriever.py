"""Adapter for Jhon's InLegalBERT + FAISS artifact format.

The model/index dependencies are imported lazily so the API can still start in
development environments that do not have torch, transformers, or faiss.
"""
from __future__ import annotations

import json
import os
import platform
from pathlib import Path
from datetime import date
from typing import Any

from app.schemas import LegalQuery, Passage
from app.services.retriever import Retriever


class DenseRetriever(Retriever):
    retrieval_mode = "dense-inlegalbert-faiss"

    def __init__(
        self,
        index_path: str | Path,
        metadata_path: str | Path,
        model_name: str = "law-ai/InLegalBERT",
        cases_path: str | Path | None = None,
        max_length: int = 256,
    ):
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.model_name = model_name
        self.max_length = max_length
        self.cases_path = Path(cases_path) if cases_path else None

        if not self.index_path.is_file():
            raise FileNotFoundError(f"Dense index not found: {self.index_path}")
        if not self.metadata_path.is_file():
            raise FileNotFoundError(f"Dense metadata not found: {self.metadata_path}")

        # macOS Conda environments can load separate OpenMP runtimes through
        # PyTorch and FAISS. Keep the API process alive when both are used.
        if platform.system() == "Darwin":
            os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        try:
            import faiss
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Dense retrieval requires faiss, torch, and transformers"
            ) from exc

        self._faiss = faiss
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name)
        if torch.cuda.is_available():
            self._device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            self._device = torch.device("mps")
        else:
            self._device = torch.device("cpu")
        self._model.to(self._device)
        self._model.eval()
        self._index = faiss.read_index(str(self.index_path))
        self._metadata = self._read_json(self.metadata_path)
        self._cases = self._read_cases(self.cases_path)

        if self._index.ntotal != len(self._metadata):
            raise ValueError(
                f"FAISS vectors ({self._index.ntotal}) do not match metadata rows "
                f"({len(self._metadata)})"
            )

    @staticmethod
    def _read_json(path: Path) -> list[dict[str, Any]]:
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream)
        if not isinstance(value, list):
            raise ValueError(f"Expected a JSON array in {path}")
        return value

    @staticmethod
    def _read_cases(path: Path | None) -> dict[str, dict[str, Any]]:
        if not path or not path.is_file():
            return {}
        cases = {}
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    cases[str(row["doc_id"])] = row
        return cases

    def _embed(self, text: str):
        encoded = self._tokenizer(
            [text], padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        ).to(self._device)
        with self._torch.no_grad():
            output = self._model(**encoded)
            token_embeddings = output[0]
            mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
            pooled = (token_embeddings * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            return self._torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy().astype("float32")

    def retrieve(self, query: LegalQuery, top_k: int = 5) -> list[Passage]:
        if not query.full_query.strip():
            return []
        # Start with a bounded candidate pool. Widen it only if temporal
        # filtering or duplicate chunks leave too few eligible cases.
        vector = self._embed(query.full_query)
        limit = self._index.ntotal
        candidate_count = min(limit, max(64, top_k * 20))
        while candidate_count:
            scores, ids = self._index.search(vector, candidate_count)
            results = self._passages_from_search(scores[0], ids[0], query)
            if len(results) >= top_k or candidate_count == limit:
                return results[:top_k]
            candidate_count = min(limit, candidate_count * 2)
        return []

    def retrieve_for_doc_ids(
        self, query: LegalQuery, doc_ids: set[str], top_k_per_doc: int = 2
    ) -> list[Passage]:
        """Retrieve query-relevant passages restricted to graph candidates."""
        if not query.full_query.strip() or not doc_ids:
            return []
        vector = self._embed(query.full_query)
        limit = self._index.ntotal
        candidate_count = min(limit, max(128, len(doc_ids) * top_k_per_doc * 20))
        while candidate_count:
            scores, ids = self._index.search(vector, candidate_count)
            passages = self._passages_from_search(scores[0], ids[0], query)
            selected = [p for p in passages if p.doc_id in doc_ids]
            if len(selected) >= len(doc_ids) * top_k_per_doc or candidate_count == limit:
                for passage in selected:
                    passage.relevance_reasons.append("Retrieved after citation-graph expansion")
                return selected
            candidate_count = min(limit, candidate_count * 2)
        return []

    def _passages_from_search(self, scores, ids, query: LegalQuery) -> list[Passage]:
        results = []
        cutoff = date.fromisoformat(query.query_date) if query.query_date else None
        used_cases = set()
        for score, row_id in zip(scores, ids):
            if row_id < 0 or row_id >= len(self._metadata):
                continue
            row = self._metadata[int(row_id)]
            doc_id = str(row.get("doc_id", ""))
            case = self._cases.get(doc_id, {})
            if not doc_id or doc_id == str(query.query_doc_id or "") or doc_id in used_cases:
                continue
            if cutoff:
                case_date = case.get("decision_date")
                try:
                    if not case_date or case.get("metadata_conflicts") or date.fromisoformat(str(case_date)) >= cutoff:
                        continue
                except ValueError:
                    continue
            text = str(row.get("text", "")).strip()
            if not doc_id or not text:
                continue
            used_cases.add(doc_id)
            results.append(Passage(
                chunk_id=str(row.get("chunk_id") or f"faiss-{row_id}"),
                doc_id=doc_id,
                case_name=str(row.get("case_name") or case.get("case_name") or f"Document {doc_id}"),
                source_url=case.get("url") or f"https://indiankanoon.org/doc/{doc_id}/",
                decision_date=case.get("decision_date"),
                decision_date_source=case.get("date_source"),
                page=self._int_or_none(row.get("page", row.get("page_start"))),
                section=row.get("section") or None,
                text=text,
                semantic_score=float(score),
                combined_score=float(score),
                relevance_reasons=["Dense semantic similarity using InLegalBERT"],
            ))
        return results

    @staticmethod
    def _int_or_none(value: Any) -> int | None:
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None
