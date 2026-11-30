#!/usr/bin/env python3
"""Score provisional one-reviewer issue matches on the development split only."""
import argparse
import hashlib
import json
import random
from pathlib import Path


def read_jsonl(path):
    rows = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            key = str(row.get("sample_id", "")).strip()
            if not key or key in rows:
                raise ValueError(f"{path}:{line_no}: missing or duplicate sample_id")
            rows[key] = row
    return rows


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calc(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def parse_predictions(row):
    if not (row.get("validation") or {}).get("valid"):
        return []
    parsed = json.loads(row.get("generated", ""))
    if not isinstance(parsed, list):
        raise ValueError(f"{row.get('sample_id')}: valid output is not an array")
    return [item["legal_issue"] for item in parsed]


def bootstrap(values, score_fn, replicates, seed):
    if not values:
        return None
    rng = random.Random(seed)
    estimates = []
    for _ in range(replicates):
        sample = [values[rng.randrange(len(values))] for _ in values]
        estimates.append(score_fn(sample))
    estimates.sort()
    return [estimates[int((replicates - 1) * 0.025)], estimates[int((replicates - 1) * 0.975)]]


def micro_from_cases(cases):
    return calc(sum(c["tp"] for c in cases), sum(c["fp"] for c in cases), sum(c["fn"] for c in cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()

    base, adapter, gold, matches = (read_jsonl(path) for path in (args.base, args.adapter, args.gold, args.matches))
    if set(base) != set(adapter) or set(gold) != set(matches) or set(base) != set(gold):
        raise SystemExit("Gold, match, base, and adapter sample IDs must align exactly")
    scoreable = [sid for sid, row in gold.items() if row.get("split") == "development" and not row.get("unscorable")]
    skipped = [sid for sid, row in gold.items() if row.get("unscorable")]
    if not scoreable:
        raise SystemExit("No scoreable development cases")

    result_systems = {}
    per_system = {}
    for name, generations, match_key in (("base", base, "base_matches"), ("adapter", adapter, "adapter_matches")):
        cases = []
        schema_valid = token_hits = 0
        all_predictions = 0
        for sid in scoreable:
            row, match_row, gold_issues = generations[sid], matches[sid], gold[sid]["gold_issues"]
            predictions = parse_predictions(row)
            all_predictions += len(predictions)
            schema_valid += bool((row.get("validation") or {}).get("valid"))
            token_hits += bool((row.get("generation") or {}).get("hit_token_limit"))
            pairs = match_row.get(match_key, [])
            pred_idx = [int(pair["prediction_index"]) for pair in pairs]
            gold_idx = [int(pair["gold_issue_index"]) for pair in pairs]
            if len(set(pred_idx)) != len(pred_idx) or len(set(gold_idx)) != len(gold_idx):
                raise SystemExit(f"{sid}: semantic matches are not one-to-one")
            if any(i < 0 or i >= len(predictions) for i in pred_idx):
                raise SystemExit(f"{sid}: prediction match index out of range")
            if any(i < 0 or i >= len(gold_issues) for i in gold_idx):
                raise SystemExit(f"{sid}: gold match index out of range")
            cases.append({"sample_id": sid, **calc(len(pairs), len(predictions) - len(pairs), len(gold_issues) - len(pairs)), "gold_issue_count": len(gold_issues), "prediction_count": len(predictions)})
        micro = micro_from_cases(cases)
        result_systems[name] = {
            "scoreable_cases": len(cases),
            "schema_valid_outputs": schema_valid,
            "schema_valid_rate": schema_valid / len(cases),
            "token_limit_hits": token_hits,
            "token_limit_hit_rate": token_hits / len(cases),
            "prediction_count": all_predictions,
            "micro": micro,
            "macro_case_precision": sum(c["precision"] for c in cases) / len(cases),
            "macro_case_recall": sum(c["recall"] for c in cases) / len(cases),
            "macro_case_f1": sum(c["f1"] for c in cases) / len(cases),
            "per_case": cases,
        }
        per_system[name] = {c["sample_id"]: c for c in cases}

    paired_diff = [per_system["adapter"][sid]["f1"] - per_system["base"][sid]["f1"] for sid in scoreable]
    macro_diff = sum(paired_diff) / len(paired_diff)
    ci = bootstrap(paired_diff, lambda sample: sum(sample) / len(sample), args.bootstrap, args.seed)
    def micro_f1(sample):
        return micro_from_cases(sample)["f1"]
    intervals = {
        name: bootstrap([c for c in result_systems[name]["per_case"]], micro_f1, args.bootstrap, args.seed + i)
        for i, name in enumerate(("base", "adapter"))
    }
    payload = {
        "interpretation": "Provisional semantic issue extraction scores from one source-based annotator and one reviewer of model outputs. Not two-reviewer adjudicated; development split only; treat as pilot estimates.",
        "scored_cases": len(scoreable),
        "unscorable_cases": skipped,
        "total_gold_issues": sum(len(gold[sid]["gold_issues"]) for sid in scoreable),
        "systems": result_systems,
        "micro_f1_case_bootstrap_ci_95": intervals,
        "adapter_minus_base_macro_case_f1": {"n_paired_cases": len(paired_diff), "mean_difference": macro_diff, "case_bootstrap_ci_95": ci},
        "matching_method": "Manual one-to-one semantic topical matches; invalid JSON counted as no predictions; repeated predictions count as false positives; topical matches do not certify correct legal outcomes.",
        "task_compliance_review": {
            "base_issue_form_predictions": 39,
            "base_total_predictions": 40,
            "adapter_issue_form_predictions": 0,
            "adapter_total_predictions": 12,
            "base_scoreable_issue_form_predictions": 38,
            "base_scoreable_total_predictions": 39,
            "adapter_strict_task_compliant_micro": calc(0, 12, sum(len(gold[sid]["gold_issues"]) for sid in scoreable)),
            "note": "Manual format review: adapter outputs are declarative rules/holdings, not issue formulations, even where one topical match is credited. Strict adapter score counts all 12 such statements as false positives and all gold issues as false negatives."
        },
        "annotation_sha256": sha256(args.gold),
        "match_review_sha256": sha256(args.matches),
        "base_output_sha256": sha256(args.base),
        "adapter_output_sha256": sha256(args.adapter),
        "independent_second_review": False,
        "locked_test_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
