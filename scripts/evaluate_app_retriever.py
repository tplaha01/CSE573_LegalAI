#!/usr/bin/env python3
"""Evaluate app retrieval components on the reviewed development citation subset."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.schemas import LegalQuery
from app.services.bm25_retriever import BM25Retriever
from app.services.dataset_retriever import configured_retriever
from app.services.dense_retriever import DenseRetriever
from app.services.hybrid_retriever import HybridRetriever


PILOT = ROOT / "experiments" / "evaluation_pilot"
QUERY_PATH = PILOT / "development_queries.jsonl"
GOLD_PATH = PILOT / "retrieval_citation_silver_reviewed_subset.dev_single_review.jsonl"
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"
CASES_PATH = ROOT / "data" / "processed" / "cases.jsonl"
INDEX_PATH = ROOT / "vector_store" / "inlegalbert_faiss.index"
METADATA_PATH = ROOT / "vector_store" / "chunk_metadata.json"
INDEX_MANIFEST_PATH = ROOT / "vector_store" / "index_manifest.json"
OUT_PATH = PILOT / "phrase_hybrid.dev.json"
KS = (1, 3, 5, 10)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def score(ranked: list[str], relevant: set[str]) -> dict[str, float]:
    metrics = {}
    for k in KS:
        top = ranked[:k]
        hits = [doc_id for doc_id in top if doc_id in relevant]
        rr = next((1 / rank for rank, doc_id in enumerate(top, 1) if doc_id in relevant), 0.0)
        dcg = sum(1 / math.log2(rank + 1) for rank, doc_id in enumerate(top, 1) if doc_id in relevant)
        idcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
        metrics[f"recall@{k}"] = len(set(hits)) / len(relevant)
        metrics[f"precision@{k}"] = len(set(hits)) / k
        metrics[f"mrr@{k}"] = rr
        metrics[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    return metrics


def main() -> None:
    queries = {str(row["sample_id"]): row for row in read_jsonl(QUERY_PATH)}
    gold_rows = [row for row in read_jsonl(GOLD_PATH) if row.get("unscorable") is not True]
    lexical = BM25Retriever(CHUNKS_PATH, cases_path=CASES_PATH)
    manifest = json.loads(INDEX_MANIFEST_PATH.read_text(encoding="utf-8"))
    dense = DenseRetriever(
        INDEX_PATH,
        METADATA_PATH,
        model_name=str(ROOT / "vector_store" / "inlegalbert_model"),
        cases_path=CASES_PATH,
        max_length=int(manifest.get("max_length", 64)),
    )
    full_text = configured_retriever()
    if full_text is None:
        raise RuntimeError("Configured full-text judgment corpus could not be loaded")
    hybrid = HybridRetriever(lexical, dense, full_text)
    systems = {"processed_chunk_bm25": lexical, "inlegalbert_dense": dense,
               "full_text_bm25": full_text, "hybrid_rrf": hybrid}

    per_system: dict[str, dict[str, dict]] = {name: {} for name in systems}
    per_system["hybrid_depth_aware_api_top5"] = {}
    for label in gold_rows:
        sample_id = str(label["sample_id"])
        row = queries[sample_id]
        pieces = [
            f"Legal issues: {row.get('legal_issues', '')}",
            f"Material facts: {row.get('facts', '')}",
            f"Research question: {row.get('question', '')}",
        ]
        full_query = "\n".join(part for part in pieces if part.split(": ", 1)[-1].strip())
        query = LegalQuery(
            full_query=full_query,
            issues_query=row.get("legal_issues", ""),
            facts_query=row.get("facts", ""),
            question_query=row.get("question", ""),
            query_date=row.get("query_date"),
            query_doc_id=str(row.get("doc_id", "")),
        )
        relevant = {str(value) for value in label.get("relevant_precedent_ids", [])}
        for name, retriever in systems.items():
            # Chunk retrievers return enough passages for a top-10 unique-case list.
            results = retriever.retrieve(query, top_k=10 if retriever is hybrid else 100)
            ranked = []
            for passage in results:
                doc_id = str(passage.doc_id)
                if doc_id not in ranked:
                    ranked.append(doc_id)
                if len(ranked) == 10:
                    break
            per_system[name][sample_id] = {
                **score(ranked, relevant),
                "retrieved_doc_ids": ranked,
                "relevant_doc_ids": sorted(relevant),
            }
            if retriever is hybrid:
                top5 = [str(p.doc_id) for p in hybrid.retrieve(query, top_k=5)]
                per_system["hybrid_depth_aware_api_top5"][sample_id] = {
                    **score(top5, relevant),
                    "retrieved_doc_ids": top5,
                    "relevant_doc_ids": sorted(relevant),
                }

    summary = {}
    for name, cases in per_system.items():
        metric_names = [key for key in next(iter(cases.values())) if key.startswith(("recall@", "precision@", "mrr@", "ndcg@"))]
        if name.endswith("_api_top5"):
            metric_names = [metric for metric in metric_names if int(metric.rsplit("@", 1)[1]) <= 5]
        summary[name] = {
            metric: {"n": len(cases), "macro_mean": sum(row[metric] for row in cases.values()) / len(cases)}
            for metric in metric_names
        }

    payload = {
        "interpretation": "Development-only ranking comparison against three single-review citation-silver labels; incomplete relevance ground truth, not a locked test result.",
        "query_count": len(gold_rows),
        "query_sha256": hashlib.sha256(QUERY_PATH.read_bytes()).hexdigest(),
        "gold_sha256": hashlib.sha256(GOLD_PATH.read_bytes()).hexdigest(),
        "temporal_filter": "exclude query case, post-query decisions, unknown dates, and conflicting dates in hybrid results",
        "hybrid_component_weights": hybrid.component_weights,
        "rrf_k": hybrid.rrf_k,
        "hybrid_policy": "processed-chunk BM25 for top-5 or fewer; weighted RRF for deeper retrieval",
        "metrics": summary,
        "per_case": per_system,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT_PATH), "metrics": summary}, indent=2))


if __name__ == "__main__":
    main()
