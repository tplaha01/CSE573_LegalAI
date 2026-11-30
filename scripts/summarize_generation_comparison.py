#!/usr/bin/env python3
"""Summarize operational and retrieval-parity metrics for captured app runs."""
import argparse
from collections import Counter
from datetime import date
import json
import math
import random
import re
import sys
from pathlib import Path


def read_run(path):
    rows = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id = str(row.get("sample_id") or "").strip()
        if not sample_id or sample_id in rows:
            raise ValueError(f"{path}:{line_number}: missing or duplicate sample_id")
        rows[sample_id] = row
    if not rows:
        raise ValueError(f"{path}: no captured rows")
    return rows


def summarize(rows):
    total = len(rows)
    returned = {key: row for key, row in rows.items() if not row.get("request_error") and row.get("response")}
    modes = Counter()
    failures = Counter()
    anchors = citation_meta = 0
    claim_count = citation_count = precedent_count = 0
    provider_models = Counter()
    finish_reasons = Counter()
    dated_precedents = future_precedents = 0
    query_case_retrievals = []
    future_case_retrievals = []
    prompt_versions = set()
    corpus_hashes = set()
    query_hashes = set()
    for sample_id, row in rows.items():
        if row.get("query_set_sha256"):
            query_hashes.add(row["query_set_sha256"])
        health = row.get("app_health") or {}
        if health.get("prompt_version"):
            prompt_versions.add(health["prompt_version"])
        if health.get("corpus_sha256"):
            corpus_hashes.add(health["corpus_sha256"])
        if row.get("request_error"):
            failures[f"request: {row['request_error'].split(':', 1)[0]}"] += 1
            continue
        response = row.get("response") or {}
        metadata = response.get("run_metadata") or {}
        modes[metadata.get("generation_mode") or "unknown"] += 1
        if metadata.get("generation_failure"):
            failures[f"generation: {metadata['generation_failure']}"] += 1
        anchors += metadata.get("claim_anchor_validation") == "passed"
        citation_meta += metadata.get("citation_metadata_validation") == "passed"
        provider = metadata.get("provider_metadata") or {}
        if provider.get("provider_model"):
            provider_models[provider["provider_model"]] += 1
        if provider.get("finish_reason"):
            finish_reasons[provider["finish_reason"]] += 1
        analysis = str(response.get("analysis") or "")
        claim_count += len(re.findall(r"(?m)^\s*[-•]\s+", analysis))
        citation_count += len(response.get("citations") or [])
        precedent_count += len(response.get("precedents") or [])
        request = row.get("request") or {}
        query_id = str(request.get("query_doc_id") or "")
        query_date_text = str(request.get("query_date") or "")
        query_date = date.fromisoformat(query_date_text) if query_date_text else None
        precedents = response.get("precedents") or []
        if any(str(item.get("doc_id") or "") == query_id for item in precedents):
            query_case_retrievals.append(sample_id)
        for precedent in precedents:
            doc_id = str(precedent.get("doc_id") or "")
            passage_dates = {
                str(passage.get("decision_date") or "")
                for passage in precedent.get("passages") or []
                if passage.get("decision_date")
            }
            for date_text in passage_dates:
                try:
                    decision_date = date.fromisoformat(date_text)
                except ValueError:
                    continue
                dated_precedents += 1
                if query_date and decision_date > query_date:
                    future_precedents += 1
                    future_case_retrievals.append({"sample_id": sample_id, "doc_id": doc_id, "decision_date": date_text})
    llm_accepted = modes.get("llm", 0)
    return {
        "cases": total,
        "request_responses": len(returned),
        "request_failures": total - len(returned),
        "request_success_rate": len(returned) / total,
        "generation_modes": dict(modes),
        "llm_accepted_answers": llm_accepted,
        "llm_accepted_rate_all_cases": llm_accepted / total,
        "llm_accepted_rate_wilson_ci_95": wilson_interval(llm_accepted, total),
        "llm_accepted_rate_returned_cases": llm_accepted / len(returned) if returned else None,
        "extractive_or_other_fallbacks": sum(count for mode, count in modes.items() if mode != "llm"),
        "claim_anchor_validation_passed": anchors,
        "citation_metadata_validation_passed": citation_meta,
        "displayed_claim_bullets": claim_count,
        "citation_records": citation_count,
        "retrieved_precedent_records": precedent_count,
        "query_case_retrievals": query_case_retrievals,
        "dated_precedent_decisions": dated_precedents,
        "future_precedent_decisions_after_query_date": future_precedents,
        "future_precedent_cases": future_case_retrievals,
        "provider_models": dict(provider_models),
        "finish_reasons": dict(finish_reasons),
        "failure_reasons": dict(failures),
        "prompt_versions": sorted(prompt_versions),
        "corpus_sha256_values": sorted(corpus_hashes),
        "query_set_sha256_values": sorted(query_hashes),
        "successful_rows": returned,
    }


def wilson_interval(successes, total, z=1.959963984540054):
    if total == 0:
        return None
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def paired_rate_difference(left, right, field, replicates=10000, seed=20261129):
    case_ids = sorted(set(left) & set(right))
    differences = []
    for sample_id in case_ids:
        left_row, right_row = left[sample_id], right[sample_id]
        if field == "request_success":
            left_value = bool(not left_row.get("request_error") and left_row.get("response"))
            right_value = bool(not right_row.get("request_error") and right_row.get("response"))
        else:
            left_value = bool(
                not left_row.get("request_error")
                and (left_row.get("response") or {}).get("run_metadata", {}).get("generation_mode") == "llm"
            )
            right_value = bool(
                not right_row.get("request_error")
                and (right_row.get("response") or {}).get("run_metadata", {}).get("generation_mode") == "llm"
            )
        differences.append(int(left_value) - int(right_value))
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
        "interval": "paired case-level percentile bootstrap",
        "replicates": replicates,
        "seed": seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--qwen-name", default="qwen", help="Label for the left-hand run (default: qwen)")
    parser.add_argument("--comparator", type=Path, required=True)
    parser.add_argument("--comparator-name", default="comparator")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        qwen_rows = read_run(args.qwen)
        comparator_rows = read_run(args.comparator)
        if set(qwen_rows) != set(comparator_rows):
            raise ValueError("Run files must contain identical sample IDs")
        qwen = summarize(qwen_rows)
        comparator = summarize(comparator_rows)
        qwen_success = qwen.pop("successful_rows")
        comparator_success = comparator.pop("successful_rows")
        paired = sorted(set(qwen_success) & set(comparator_success))
        same_order = 0
        for sample_id in paired:
            qwen_ids = [str(item.get("doc_id") or "") for item in qwen_success[sample_id]["response"].get("precedents", [])]
            other_ids = [str(item.get("doc_id") or "") for item in comparator_success[sample_id]["response"].get("precedents", [])]
            same_order += qwen_ids == other_ids
        payload = {
            "interpretation": "Operational and retrieval-parity diagnostics only. These do not measure legal correctness, claim support, issue F1, or retrieval relevance.",
            "systems": {args.qwen_name: qwen, args.comparator_name: comparator},
            "paired_retrieval": {
                "cases_with_both_responses": len(paired),
                "identical_ordered_precedent_id_lists": same_order,
                "identical_ordered_retrieval_rate": same_order / len(paired) if paired else None,
                "case_ids": paired,
            },
            "paired_operational_differences_left_minus_right": {
                "labels": {"left": args.qwen_name, "right": args.comparator_name},
                "request_success_rate": paired_rate_difference(qwen_rows, comparator_rows, "request_success"),
                "accepted_generation_rate": paired_rate_difference(qwen_rows, comparator_rows, "accepted_generation"),
            },
            "artifacts": {"qwen": str(args.qwen), args.comparator_name: str(args.comparator)},
        }
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Cannot summarize generation comparison: {exc}", file=sys.stderr)
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
