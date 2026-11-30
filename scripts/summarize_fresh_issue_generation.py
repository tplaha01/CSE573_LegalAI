#!/usr/bin/env python3
"""Summarize paired base/adapter issue-generation diagnostics without gold labels."""
import argparse
import hashlib
import json
import random
import re
import statistics
from pathlib import Path


def read_rows(path):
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


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bootstrap_mean_ci(values, replicates=10000, seed=20261129):
    if not values:
        return None
    rng = random.Random(seed)
    means = sorted(
        sum(values[rng.randrange(len(values))] for _ in values) / len(values)
        for _ in range(replicates)
    )
    return [means[int((replicates - 1) * 0.025)], means[int((replicates - 1) * 0.975)]]


def summarize(rows):
    valid = [bool((row.get("validation") or {}).get("valid")) for row in rows.values()]
    truncated = [bool((row.get("generation") or {}).get("hit_token_limit")) for row in rows.values()]
    latencies = [float((row.get("generation") or {}).get("latency_seconds", 0)) for row in rows.values()]
    tokens = [int((row.get("generation") or {}).get("new_tokens", 0)) for row in rows.values()]
    issue_counts = [int((row.get("validation") or {}).get("issue_count", 0)) for row in rows.values() if (row.get("validation") or {}).get("valid")]
    issues = []
    for row in rows.values():
        if (row.get("validation") or {}).get("valid"):
            issues.extend(item["legal_issue"].strip() for item in json.loads(row.get("generated", "[]")))
    normalized_issues = [re.sub(r"[^\w\s]", " ", issue.casefold()).split() for issue in issues]
    normalized_issues = [" ".join(issue) for issue in normalized_issues]
    unique_issue_count = len(set(normalized_issues))
    return {
        "cases": len(rows),
        "schema_valid": sum(valid),
        "schema_valid_rate": sum(valid) / len(rows) if rows else None,
        "token_limit_hits": sum(truncated),
        "token_limit_hit_rate": sum(truncated) / len(rows) if rows else None,
        "valid_issue_count": {"n_valid_outputs": len(issue_counts), "total": sum(issue_counts), "mean_per_valid_output": statistics.mean(issue_counts) if issue_counts else None},
        "valid_issue_string_uniqueness": {"total_strings": len(issues), "unique_normalized_strings": unique_issue_count, "duplicate_strings": len(issues) - unique_issue_count, "unique_ratio": unique_issue_count / len(issues) if issues else None},
        "latency_seconds": {"mean": statistics.mean(latencies) if latencies else None, "median": statistics.median(latencies) if latencies else None, "total": sum(latencies)},
        "new_tokens": {"mean": statistics.mean(tokens) if tokens else None, "median": statistics.median(tokens) if tokens else None, "total": sum(tokens)},
        "invalid_reasons": _counts((row.get("validation") or {}).get("error", "") for row in rows.values() if not (row.get("validation") or {}).get("valid")),
    }


def _counts(values):
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    base, adapter = read_rows(args.base), read_rows(args.adapter)
    expected = {str(json.loads(line)["sample_id"]) for line in args.input.read_text(encoding="utf-8-sig").splitlines() if line.strip()}
    if set(base) != expected or set(adapter) != expected:
        raise SystemExit("Base/adapter sample IDs do not exactly match the development input")
    base_meta = next(iter(base.values())).get("run_metadata") or {}
    adapter_meta = next(iter(adapter.values())).get("run_metadata") or {}
    if {r.get("run_metadata", {}).get("input_sha256") for r in base.values()} != {r.get("run_metadata", {}).get("input_sha256") for r in adapter.values()}:
        raise SystemExit("Base and adapter used different input hashes")
    for key in ("model", "model_revision", "issue_prompt_version", "max_new_tokens", "do_sample", "thinking_enabled"):
        if base_meta.get(key) != adapter_meta.get(key):
            raise SystemExit(f"Base and adapter differ on shared setting: {key}")

    base_scores, adapter_scores = summarize(base), summarize(adapter)
    valid_diff = [int(bool((adapter[sid].get("validation") or {}).get("valid"))) - int(bool((base[sid].get("validation") or {}).get("valid"))) for sid in sorted(expected)]
    trunc_diff = [int(bool((adapter[sid].get("generation") or {}).get("hit_token_limit"))) - int(bool((base[sid].get("generation") or {}).get("hit_token_limit"))) for sid in sorted(expected)]
    latency_diff = [float((adapter[sid].get("generation") or {}).get("latency_seconds", 0)) - float((base[sid].get("generation") or {}).get("latency_seconds", 0)) for sid in sorted(expected)]
    payload = {
        "interpretation": "Paired development-only generation diagnostics. Valid JSON is not issue correctness; no gold labels are included, so issue precision/recall/F1 are not computable.",
        "systems": {"base": base_scores, "adapter": adapter_scores},
        "paired_adapter_minus_base": {
            "schema_valid_rate_difference": {"mean": sum(valid_diff) / len(valid_diff), "case_bootstrap_ci_95": bootstrap_mean_ci(valid_diff)},
            "token_limit_hit_rate_difference": {"mean": sum(trunc_diff) / len(trunc_diff), "case_bootstrap_ci_95": bootstrap_mean_ci(trunc_diff, seed=20261130)},
            "latency_seconds_difference": {"mean": sum(latency_diff) / len(latency_diff), "case_bootstrap_ci_95": bootstrap_mean_ci(latency_diff, seed=20261201)},
        },
        "run_metadata": {"base": base_meta, "adapter": adapter_meta, "input_sha256": sha256(args.input), "base_output_sha256": sha256(args.base), "adapter_output_sha256": sha256(args.adapter)},
        "semantic_issue_precision_recall_f1": None,
        "semantic_issue_score_reason": "Source-reviewed gold issue labels and blind adjudicated matches are not available for these 12 cases.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
