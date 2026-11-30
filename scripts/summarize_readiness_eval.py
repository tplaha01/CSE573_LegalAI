#!/usr/bin/env python3
"""Summarize adjudicated readiness reviews and paired model comparisons.

Input files are the adjudication JSONL worksheets produced by
run_readiness_eval.py, completed in each row's ``final_review`` object.
Scores are descriptive human-review summaries, not legal-accuracy guarantees.
"""
import argparse
import json
import random
import sys
from pathlib import Path


CLAIM_RATINGS = ("supported", "partly_supported", "unsupported", "contradicted", "not_assessable")
CLAIM_SCORE = {"supported": 1.0, "partly_supported": 0.5, "unsupported": 0.0, "contradicted": 0.0}
BOOLEAN_FIELDS = (
    "citation_identity_valid",
    "citation_supports_claim",
    "legal_issue_relevance",
    "current_law_validity",
    "abstention_appropriate",
    "serious_error",
)


def read_reviews(path):
    rows = {}
    query_hashes = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            sample_id = str(row.get("sample_id", "")).strip()
            review = row.get("final_review")
            if not sample_id or not isinstance(review, dict):
                raise ValueError(f"{path}:{line_number}: expected sample_id and final_review object")
            if sample_id in rows:
                raise ValueError(f"{path}:{line_number}: duplicate sample_id {sample_id}")
            rows[sample_id] = review
            if row.get("query_set_sha256"):
                query_hashes.add(row["query_set_sha256"])
    if not rows:
        raise ValueError(f"{path}: no adjudicated reviews found")
    if len(query_hashes) > 1:
        raise ValueError(f"{path}: contains multiple query-set hashes")
    return rows, next(iter(query_hashes), None)


def summarize(rows):
    claim_counts = {rating: 0 for rating in CLAIM_RATINGS}
    per_case_support = {}
    case_rates = {field: {} for field in BOOLEAN_FIELDS}
    for sample_id, review in rows.items():
        claims = review.get("claim_reviews", [])
        if not isinstance(claims, list):
            raise ValueError(f"{sample_id}: claim_reviews must be an array")
        scores = []
        for claim in claims:
            rating = str(claim.get("rating", "")).strip().lower().replace(" ", "_")
            if rating not in claim_counts:
                raise ValueError(f"{sample_id}: unknown claim rating {rating!r}")
            claim_counts[rating] += 1
            if rating in CLAIM_SCORE:
                scores.append(CLAIM_SCORE[rating])
        if scores:
            per_case_support[sample_id] = sum(scores) / len(scores)
        for field in BOOLEAN_FIELDS:
            value = review.get(field)
            if isinstance(value, bool):
                case_rates[field][sample_id] = float(value)

    claim_total = sum(claim_counts.values())
    metrics = {}
    if per_case_support:
        metrics["claim_support_score"] = per_case_support
    for field, values in case_rates.items():
        if values:
            metrics[field] = values
    summary = {
        "reviewed_cases": len(rows),
        "claim_count": claim_total,
        "claim_rating_counts": claim_counts,
        "claim_rating_rates": {
            key: (count / claim_total if claim_total else None)
            for key, count in claim_counts.items()
        },
        "case_macro_metrics": {
            key: {"n": len(values), "mean": sum(values.values()) / len(values)}
            for key, values in metrics.items()
        },
    }
    return summary, metrics


def percentile(sorted_values, quantile):
    index = (len(sorted_values) - 1) * quantile
    low = int(index)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (index - low)


def paired_bootstrap(left, right, replicates, seed):
    shared = sorted(set(left) & set(right))
    if not shared:
        return {"n_paired_cases": 0, "mean_difference": None, "ci_95": None}
    differences = [left[key] - right[key] for key in shared]
    rng = random.Random(seed)
    estimates = []
    for _ in range(replicates):
        sample = [differences[rng.randrange(len(differences))] for _ in differences]
        estimates.append(sum(sample) / len(sample))
    estimates.sort()
    return {
        "n_paired_cases": len(shared),
        "mean_difference": sum(differences) / len(differences),
        "ci_95": [percentile(estimates, 0.025), percentile(estimates, 0.975)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", action="append", required=True, metavar="LABEL=PATH",
                        help="Adjudication JSONL; repeat once per system")
    parser.add_argument("--output", type=Path, help="Write JSON summary (default: stdout)")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error("--bootstrap must be at least 100")

    systems = {}
    for spec in args.review:
        if "=" not in spec:
            parser.error("Each --review must use LABEL=PATH")
        label, filename = spec.split("=", 1)
        label = label.strip()
        if not label or label in systems:
            parser.error("Review labels must be non-empty and unique")
        try:
            rows, query_hash = read_reviews(Path(filename))
            summary, metrics = summarize(rows)
        except (OSError, ValueError) as exc:
            print(f"Cannot summarize reviews: {exc}", file=sys.stderr)
            return 2
        systems[label] = {"summary": summary, "metrics": metrics, "query_set_sha256": query_hash}

    comparisons = {}
    labels = list(systems)
    for left_index, left_label in enumerate(labels):
        for right_label in labels[left_index + 1:]:
            key = f"{left_label} minus {right_label}"
            comparisons[key] = {}
            left_hash = systems[left_label]["query_set_sha256"]
            right_hash = systems[right_label]["query_set_sha256"]
            if not left_hash or not right_hash or left_hash != right_hash:
                comparisons[key] = {"status": "not_compared_query_set_hash_missing_or_mismatched"}
                continue
            left_metrics = systems[left_label]["metrics"]
            right_metrics = systems[right_label]["metrics"]
            for metric in sorted(set(left_metrics) & set(right_metrics)):
                result = paired_bootstrap(left_metrics[metric], right_metrics[metric], args.bootstrap,
                                          args.seed)
                if result["n_paired_cases"]:
                    comparisons[key][metric] = result

    payload = {
        "interpretation": "Descriptive human-review results; not proof of legal accuracy or readiness.",
        "systems": {
            label: {**item["summary"], "query_set_sha256": item["query_set_sha256"]}
            for label, item in systems.items()
        },
        "paired_comparisons": comparisons,
        "bootstrap": {"replicates": args.bootstrap, "seed": args.seed,
                      "interval": "percentile 95% CI over paired case-level resamples"},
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
