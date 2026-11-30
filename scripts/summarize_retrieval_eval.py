#!/usr/bin/env python3
"""Score ranked case retrieval against adjudicated precedent-ID relevance labels."""
import argparse
import json
import math
import random
import sys
from pathlib import Path


def read_jsonl(path):
    rows = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id") or "").strip()
            if not sample_id or sample_id in rows:
                raise ValueError(f"{path}:{line_no}: missing or duplicate sample_id")
            rows[sample_id] = row
    return rows


def case_scores(retrieved, relevant, ks):
    relevant_set = set(relevant)
    scores = {}
    for k in ks:
        top = retrieved[:k]
        hits = [doc_id for doc_id in top if doc_id in relevant_set]
        recall = len(set(hits)) / len(relevant_set)
        precision = len(set(hits)) / k
        rr = next((1 / rank for rank, doc_id in enumerate(top, 1) if doc_id in relevant_set), 0.0)
        dcg = sum(1 / math.log2(rank + 1) for rank, doc_id in enumerate(top, 1) if doc_id in relevant_set)
        ideal_count = min(k, len(relevant_set))
        idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
        scores[f"recall@{k}"] = recall
        scores[f"precision@{k}"] = precision
        scores[f"mrr@{k}"] = rr
        scores[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    return scores


def bootstrap_ci(values, replicates, seed):
    if not values:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(replicates):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    return [means[int((replicates - 1) * 0.025)], means[int((replicates - 1) * 0.975)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Readiness run JSONL")
    parser.add_argument("--gold", type=Path, required=True, help="Adjudicated retrieval relevance JSONL")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--k", default="1,3,5,10")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    try:
        ks = sorted({int(value) for value in args.k.split(",")})
        if not ks or min(ks) < 1:
            raise ValueError("k values must be positive integers")
        runs = read_jsonl(args.run)
        gold_rows = read_jsonl(args.gold)
        query_hashes = {row.get("query_set_sha256") for row in runs.values() if row.get("query_set_sha256")}
        if len(query_hashes) > 1:
            raise ValueError("run contains more than one query-set hash")
        scoreable = {}
        rankings = {}
        skipped_unscorable = []
        for sample_id, gold_row in gold_rows.items():
            adjudicated = gold_row.get("adjudicated") or gold_row.get("provisional_review") or {
                "relevant_precedent_ids": gold_row.get("relevant_precedent_ids", []),
                "unscorable": gold_row.get("unscorable", False),
            }
            if adjudicated.get("unscorable") is True:
                skipped_unscorable.append(sample_id)
                continue
            relevant = [str(value).strip() for value in adjudicated.get("relevant_precedent_ids", []) if str(value).strip()]
            if not relevant:
                raise ValueError(f"{sample_id}: no adjudicated relevant IDs; set unscorable=true if appropriate")
            if sample_id not in runs:
                raise ValueError(f"{sample_id}: missing from run file")
            response = runs[sample_id].get("response") or {}
            retrieved = [str(item.get("doc_id", "")).strip() for item in response.get("precedents", [])]
            retrieved = [doc_id for doc_id in retrieved if doc_id]
            rankings[sample_id] = retrieved
            scoreable[sample_id] = case_scores(retrieved, relevant, ks)
        if not scoreable:
            raise ValueError("no adjudicated, scoreable cases")
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Cannot score retrieval run: {exc}", file=sys.stderr)
        return 2

    metric_names = list(next(iter(scoreable.values())))
    summary = {}
    for metric in metric_names:
        values = [case[metric] for case in scoreable.values()]
        summary[metric] = {
            "n": len(values),
            "macro_mean": sum(values) / len(values),
            "bootstrap_ci_95": bootstrap_ci(values, args.bootstrap, args.seed),
        }
    run_meta = next(iter(runs.values())).get("app_health", {})
    payload = {
        "interpretation": "Retrieval ranking against the supplied source-citation relevance labels; this subset is single-reviewer and citation-silver, not complete relevance ground truth. Not evidence of answer correctness or legal support.",
        "run_query_set_sha256": next(iter(query_hashes), None),
        "corpus_sha256": run_meta.get("corpus_sha256"),
        "retrieval": run_meta.get("retrieval"),
        "scored_cases": len(scoreable),
        "unscorable_cases": skipped_unscorable,
        "metrics": summary,
        "per_case": {sample_id: {**scoreable[sample_id], "retrieved_doc_ids": rankings[sample_id]} for sample_id in scoreable},
        "bootstrap": {"replicates": args.bootstrap, "seed": args.seed, "interval": "percentile 95% CI over case-level resamples"},
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
