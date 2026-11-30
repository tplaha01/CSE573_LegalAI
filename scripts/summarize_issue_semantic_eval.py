#!/usr/bin/env python3
"""Compute source-gold, reviewer-adjudicated semantic issue precision/recall/F1."""
import argparse
import json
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


def parse_predictions(row, sample_id):
    if not (row.get("validation") or {}).get("valid"):
        return []
    try:
        parsed = json.loads(row.get("generated", ""))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{sample_id}: output marked valid but JSON parsing failed") from exc
    if not isinstance(parsed, list):
        raise ValueError(f"{sample_id}: prediction is not a list")
    return [item["legal_issue"] for item in parsed]


def calc(counts):
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def bootstrap_diff(left, right, replicates, seed):
    differences = [left[key] - right[key] for key in sorted(set(left) & set(right))]
    if not differences:
        return {"n_paired_cases": 0, "mean_difference": None, "ci_95": None}
    rng = random.Random(seed)
    means = []
    for _ in range(replicates):
        sample = [differences[rng.randrange(len(differences))] for _ in differences]
        means.append(sum(sample) / len(sample))
    means.sort()
    return {
        "n_paired_cases": len(differences),
        "mean_difference": sum(differences) / len(differences),
        "ci_95": [means[int((replicates - 1) * 0.025)], means[int((replicates - 1) * 0.975)]],
    }


def summarize(generation, adjudication, gold_rows, blind_label):
    totals = {"tp": 0, "fp": 0, "fn": 0}
    case_scores = {}
    valid = truncated = 0
    scored = 0
    for sample_id, gold_row in gold_rows.items():
        gold_record = gold_row.get("adjudicated") or {}
        if gold_record.get("unscorable"):
            continue
        gold_issues = gold_record.get("gold_issues") or []
        generated = generation[sample_id]
        predicted = parse_predictions(generated, sample_id)
        valid += bool((generated.get("validation") or {}).get("valid"))
        truncated += bool((generated.get("generation") or {}).get("hit_token_limit"))

        review = adjudication[sample_id]
        pairs = review.get(f"adjudicated_matches_{blind_label}")
        if pairs is None:
            raise ValueError(f"{sample_id}: missing adjudicated matches for system {blind_label}")
        pred_indexes, gold_indexes = [], []
        for pair in pairs:
            pred_index = int(pair["prediction_index"])
            gold_index = int(pair["gold_issue_index"])
            if not 0 <= pred_index < len(predicted) or not 0 <= gold_index < len(gold_issues):
                raise ValueError(f"{sample_id}: adjudicated match index is out of range")
            pred_indexes.append(pred_index)
            gold_indexes.append(gold_index)
        if len(set(pred_indexes)) != len(pred_indexes) or len(set(gold_indexes)) != len(gold_indexes):
            raise ValueError(f"{sample_id}: semantic matches must be one-to-one")
        counts = {"tp": len(pairs), "fp": len(predicted) - len(pairs), "fn": len(gold_issues) - len(pairs)}
        totals = {key: totals[key] + counts[key] for key in totals}
        case_scores[sample_id] = calc(counts)
        scored += 1

    micro = calc(totals)
    return {
        "scored_cases": scored,
        "schema_valid_outputs": valid,
        "schema_valid_rate": valid / scored if scored else None,
        "token_limit_hits": truncated,
        "token_limit_hit_rate": truncated / scored if scored else None,
        "micro": micro,
        "macro_case_precision": sum(row["precision"] for row in case_scores.values()) / len(case_scores) if case_scores else None,
        "macro_case_recall": sum(row["recall"] for row in case_scores.values()) / len(case_scores) if case_scores else None,
        "macro_case_f1": sum(row["f1"] for row in case_scores.values()) / len(case_scores) if case_scores else None,
        "per_case": case_scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--adjudication", type=Path, required=True)
    parser.add_argument("--system-key", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error("--bootstrap must be at least 100")

    try:
        key = json.loads(args.system_key.read_text(encoding="utf-8"))
        blind_for_system = {system: blind for blind, system in key.items()}
        if set(blind_for_system) != {"base", "adapter"}:
            raise ValueError("System key must map blind labels to base and adapter")
        base = read_jsonl(args.base)
        adapter = read_jsonl(args.adapter)
        gold = read_jsonl(args.gold)
        adjudication = read_jsonl(args.adjudication)
        expected = set(gold)
        if set(base) != expected or set(adapter) != expected or set(adjudication) != expected:
            raise ValueError("Base, adapter, gold, and adjudication rows must align exactly")
        base_hashes = {row.get("run_metadata", {}).get("input_sha256") for row in base.values()}
        adapter_hashes = {row.get("run_metadata", {}).get("input_sha256") for row in adapter.values()}
        if len(base_hashes) != 1 or base_hashes != adapter_hashes:
            raise ValueError("Base and adapter must share one identical input-file hash")
        base_review = summarize(base, adjudication, gold, blind_for_system["base"])
        adapter_review = summarize(adapter, adjudication, gold, blind_for_system["adapter"])
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Cannot score semantic issue evaluation: {exc}", file=sys.stderr)
        return 2

    paired = bootstrap_diff(
        {sample_id: row["f1"] for sample_id, row in adapter_review["per_case"].items()},
        {sample_id: row["f1"] for sample_id, row in base_review["per_case"].items()},
        args.bootstrap, args.seed
    )
    payload = {
        "interpretation": "Semantic issue F1 against two-reviewer, source-adjudicated issue labels; diagnostic pilot, not broad proof.",
        "systems": {"base": base_review, "adapter": adapter_review},
        "adapter_minus_base_macro_case_f1": paired,
        "input_sha256": next(iter(base_hashes)),
        "bootstrap": {"replicates": args.bootstrap, "seed": args.seed, "interval": "paired case-level percentile 95% CI"},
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
