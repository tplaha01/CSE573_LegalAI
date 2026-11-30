#!/usr/bin/env python3
"""Compare base and adapter issue outputs against the same reference labels.

Text-exact scores are diagnostic only. They are not semantic legal-issue F1;
that requires source-verified labels and reviewer-adjudicated issue matches.
"""
import argparse
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path


def read_jsonl(path):
    rows = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id") or row.get("doc_id") or "").strip()
            if not sample_id or sample_id in rows:
                raise ValueError(f"{path}:{line_no}: missing or duplicate sample_id")
            rows[sample_id] = row
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def issue_list(text, sample_id, field):
    try:
        value = json.loads(text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{sample_id}: {field} is not valid JSON") from exc
    if not isinstance(value, list) or any(
        not isinstance(item, dict)
        or set(item) != {"legal_issue"}
        or not isinstance(item["legal_issue"], str)
        or not item["legal_issue"].strip()
        for item in value
    ):
        raise ValueError(f"{sample_id}: {field} is not a legal_issue array")
    return [item["legal_issue"].strip() for item in value]


def normalize_issue(text):
    value = unicodedata.normalize("NFKC", text).casefold()
    value = re.sub(r"[^\w\s]", " ", value)
    return " ".join(value.split())


def exact_counts(gold, predicted):
    remaining = Counter(normalize_issue(issue) for issue in gold)
    tp = 0
    for issue in predicted:
        key = normalize_issue(issue)
        if remaining[key]:
            tp += 1
            remaining[key] -= 1
    return {"tp": tp, "fp": len(predicted) - tp, "fn": len(gold) - tp}


def scores(counts):
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def bootstrap_difference(left, right, replicates, seed):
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
        "ci_95": [estimates[int((replicates - 1) * 0.025)], estimates[int((replicates - 1) * 0.975)]],
    }


def summarize(rows, label):
    totals = Counter()
    per_case_f1 = {}
    valid = truncated = 0
    for sample_id, row in rows.items():
        reference = issue_list(row.get("reference", ""), sample_id, "reference")
        generation = row.get("generation") or {}
        validation = row.get("validation") or {}
        is_valid = bool(validation.get("valid"))
        hit_limit = bool(generation.get("hit_token_limit"))
        valid += is_valid
        truncated += hit_limit
        generated_text = row.get("generated", "")
        if is_valid:
            predicted = issue_list(generated_text, sample_id, "generated")
        else:
            predicted = []
        counts = exact_counts(reference, predicted)
        totals.update(counts)
        per_case_f1[sample_id] = scores(counts)["f1"]
    aggregate = scores(totals)
    return {
        "label": label,
        "n_cases": len(rows),
        "schema_valid_outputs": valid,
        "schema_valid_rate": valid / len(rows),
        "token_limit_hits": truncated,
        "token_limit_hit_rate": truncated / len(rows),
        "micro_exact_against_reference": {**dict(totals), **aggregate},
        "macro_case_exact_f1": sum(per_case_f1.values()) / len(per_case_f1),
        "per_case_exact_f1": per_case_f1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error("--bootstrap must be at least 100")

    try:
        base_rows = read_jsonl(args.base)
        adapter_rows = read_jsonl(args.adapter)
        if set(base_rows) != set(adapter_rows):
            raise ValueError("Base and adapter files must contain the same sample IDs")
        base_meta = {json.dumps(row.get("run_metadata", {}), sort_keys=True) for row in base_rows.values()}
        adapter_meta = {json.dumps(row.get("run_metadata", {}), sort_keys=True) for row in adapter_rows.values()}
        for row in [*base_rows.values(), *adapter_rows.values()]:
            if not row.get("run_metadata", {}).get("input_sha256"):
                raise ValueError("Run metadata must include the input SHA-256")
        if {row["run_metadata"]["input_sha256"] for row in base_rows.values()} != {
            row["run_metadata"]["input_sha256"] for row in adapter_rows.values()
        }:
            raise ValueError("Base and adapter runs used different input files")
        for sample_id in base_rows:
            if base_rows[sample_id].get("reference") != adapter_rows[sample_id].get("reference"):
                raise ValueError(f"{sample_id}: reference labels differ between systems")
        base = summarize(base_rows, "base")
        adapter = summarize(adapter_rows, "adapter")
    except (OSError, ValueError, KeyError) as exc:
        print(f"Cannot compare issue runs: {exc}", file=sys.stderr)
        return 2

    paired = bootstrap_difference(
        adapter["per_case_exact_f1"], base["per_case_exact_f1"], args.bootstrap, args.seed
    )
    payload = {
        "interpretation": (
            "Exact normalized string match against supplied silver references only; "
            "not semantic issue accuracy or a clean final evaluation."
        ),
        "systems": {"base": base, "adapter": adapter},
        "paired_adapter_minus_base_macro_f1": paired,
        "run_metadata_consistency": {
            "base_metadata_variants": len(base_meta),
            "adapter_metadata_variants": len(adapter_meta),
            "same_model_revision": {
                "base": next(iter(base_rows.values())).get("run_metadata", {}).get("model_revision"),
                "adapter": next(iter(adapter_rows.values())).get("run_metadata", {}).get("model_revision"),
            },
            "same_prompt_version": next(iter(base_rows.values())).get("run_metadata", {}).get("issue_prompt_version")
            == next(iter(adapter_rows.values())).get("run_metadata", {}).get("issue_prompt_version"),
            "same_max_new_tokens": next(iter(base_rows.values())).get("run_metadata", {}).get("max_new_tokens")
            == next(iter(adapter_rows.values())).get("run_metadata", {}).get("max_new_tokens"),
        },
        "bootstrap": {"replicates": args.bootstrap, "seed": args.seed, "interval": "paired case bootstrap 95% percentile CI"},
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
