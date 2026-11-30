#!/usr/bin/env python3
"""Compare current full-query BM25 with structured-field-weighted BM25.

Development-only: uses the same corpus, query text, filters, and reviewed
citation-silver subset for both variants. The returned list is top 10 so @10
metrics are genuine. The gold subset is sparse and single-reviewed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.schemas import CaseAnalysisRequest
from app.services.dataset_retriever import DatasetRetriever, load_csv_passages
from app.services.query_builder import LegalQueryBuilder


WORKSPACE = ROOT.parent.parent
DEFAULT_CORPUS = WORKSPACE / "supreme_court_judgments-20261128T034915Z-1-003" / "supreme_court_judgments" / "dataset_land_dispute" / "case_years_with_text.csv"
PILOT = ROOT / "experiments" / "evaluation_pilot"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def case_scores(ranked: list[str], relevant: set[str], ks: tuple[int, ...]) -> dict:
    result = {}
    for k in ks:
        top = ranked[:k]
        hits = [doc_id for doc_id in top if doc_id in relevant]
        dcg = sum(1 / math.log2(rank + 1) for rank, doc_id in enumerate(top, 1) if doc_id in relevant)
        idcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
        result[f"recall@{k}"] = len(set(hits)) / len(relevant)
        result[f"precision@{k}"] = len(set(hits)) / k
        result[f"mrr@{k}"] = next((1 / rank for rank, doc_id in enumerate(top, 1) if doc_id in relevant), 0.0)
        result[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    return result


def bootstrap(values: list[float], reps: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    samples = sorted(sum(values[rng.randrange(len(values))] for _ in values) / len(values) for _ in range(reps))
    return [samples[int((reps - 1) * 0.025)], samples[int((reps - 1) * 0.975)]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--queries", type=Path, default=PILOT / "development_queries.jsonl")
    parser.add_argument("--gold", type=Path, default=PILOT / "retrieval_citation_silver_reviewed_subset.dev_single_review.jsonl")
    parser.add_argument("--output", type=Path, default=PILOT / "retrieval_query_weighting_comparison.dev.json")
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()

    queries = {}
    with args.queries.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                queries[str(row["sample_id"])] = row
    gold = {}
    with args.gold.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get("unscorable") is not True and row.get("relevant_precedent_ids"):
                    gold[str(row["sample_id"])] = {str(value) for value in row["relevant_precedent_ids"]}
    if not gold or not set(gold).issubset(queries):
        raise ValueError("Reviewed development labels must match query sample IDs")

    print(f"Loading corpus {args.corpus} ...", flush=True)
    passages = load_csv_passages(args.corpus)
    baseline = DatasetRetriever(passages, corpus_kind="judgment_text", source_path=args.corpus,
                                corpus_sha256=file_sha256(args.corpus), query_mode="full_query")
    weighted = DatasetRetriever(passages, corpus_kind="judgment_text", source_path=args.corpus,
                                corpus_sha256=baseline.corpus_sha256, query_mode="field_weighted")
    builder = LegalQueryBuilder()
    query_rows = {key: queries[key] for key in gold}
    variants = {"full_query_bm25": baseline, "field_weighted_bm25": weighted}
    systems = {}
    ks = (1, 3, 5, 10)

    for name, retriever in variants.items():
        per_case = {}
        for sample_id, row in query_rows.items():
            request = CaseAnalysisRequest(
                facts=row.get("facts", ""), legal_issues=row.get("legal_issues", ""),
                petitioner_arguments=row.get("petitioner_arguments", ""),
                respondent_arguments=row.get("respondent_arguments", ""),
                evidence=row.get("evidence", ""), statutes=row.get("statutes", ""),
                question=row.get("question", ""), query_date=row.get("query_date"),
                query_doc_id=str(row.get("doc_id", "")), top_k=10, use_graph=False,
            )
            query = builder.build(request)
            passages_out = retriever.retrieve(query, top_k=10)
            ranked = [str(p.doc_id) for p in passages_out]
            per_case[sample_id] = {
                **case_scores(ranked, gold[sample_id], ks),
                "relevant_ids": sorted(gold[sample_id]),
                "retrieved_ids": ranked,
                "retrieved_titles": [p.case_name for p in passages_out],
            }
        metric_names = list(next(iter(per_case.values())))
        metrics = {}
        for metric in metric_names:
            if metric in {"relevant_ids", "retrieved_ids", "retrieved_titles"}:
                continue
            values = [case[metric] for case in per_case.values()]
            metrics[metric] = {"n": len(values), "macro_mean": sum(values) / len(values),
                               "case_bootstrap_ci_95": bootstrap(values, args.bootstrap, 20261129)}
        systems[name] = {"metrics": metrics, "per_case": per_case}

    paired = {}
    for metric in systems["full_query_bm25"]["metrics"]:
        differences = [systems["field_weighted_bm25"]["per_case"][sid][metric]
                       - systems["full_query_bm25"]["per_case"][sid][metric] for sid in gold]
        paired[metric] = {"mean_difference_weighted_minus_full": sum(differences) / len(differences),
                          "case_bootstrap_ci_95": bootstrap(differences, args.bootstrap, 20261130)}

    payload = {
        "interpretation": "Same app dataset retriever and top-10 candidate budget; field-weighting is a development candidate. The three labels are one-review citation-silver judgments, not complete relevance ground truth.",
        "split": "development only; locked test untouched",
        "query_count": len(gold), "query_sha256": file_sha256(args.queries),
        "corpus_sha256": file_sha256(args.corpus), "retrieval": "dataset-bm25",
        "k_values": list(ks), "systems": systems, "paired_differences": paired,
        "bootstrap": {"replicates": args.bootstrap, "seed": 20261129, "unit": "query case"},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "metrics": {name: data["metrics"] for name, data in systems.items()},
                      "paired_differences": paired}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
