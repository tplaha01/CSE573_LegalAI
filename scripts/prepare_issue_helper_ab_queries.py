#!/usr/bin/env python3
"""Prepare paired app inputs with issue helper off vs adapter suggestions on."""
import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "experiments/evaluation_pilot"
DEV_QUERIES = PILOT / "development_queries.jsonl"
ISSUE_INPUTS = PILOT / "issue_gold_annotations.template.jsonl"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-run", type=Path, required=True, help="Fresh 12-case adapter generation JSONL from Sol")
    parser.add_argument("--output-dir", type=Path, default=PILOT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    issue_inputs = {
        row["sample_id"]: row for row in read_jsonl(ISSUE_INPUTS)
        if row.get("split") == "development"
    }
    authored_queries = {
        row["sample_id"]: row for row in read_jsonl(DEV_QUERIES)
        if row.get("split") == "development"
    }
    generated = {row["sample_id"]: row for row in read_jsonl(args.adapter_run)}
    if set(issue_inputs) != set(generated):
        raise ValueError("Adapter run must contain exactly the 12 issue-extraction development samples")
    if not set(issue_inputs) <= set(authored_queries):
        raise ValueError("Every issue development sample must have a matching full-answer development query")

    off_rows, on_rows = [], []
    failures = []
    used = 0
    for sample_id in issue_inputs:
        issue_record = issue_inputs[sample_id]
        query = authored_queries[sample_id]
        generation = generated[sample_id]
        issue_suggestions = []
        validation = generation.get("validation") or {}
        if validation.get("valid"):
            try:
                payload = json.loads(generation.get("generated") or "")
                if not isinstance(payload, list) or any(
                    not isinstance(item, dict)
                    or set(item) != {"legal_issue"}
                    or not isinstance(item["legal_issue"], str)
                    or not item["legal_issue"].strip()
                    for item in payload
                ):
                    raise ValueError("invalid legal_issue array")
                issue_suggestions = [item["legal_issue"].strip() for item in payload]
            except (ValueError, json.JSONDecodeError):
                issue_suggestions = []
        if issue_suggestions:
            used += 1
        else:
            failures.append(sample_id)

        common = {
            "sample_id": sample_id,
            "doc_id": str(query["doc_id"]),
            "query_date": query["query_date"],
            "facts": query.get("facts", ""),
            "legal_issues": "",
            "petitioner_arguments": issue_record["model_input"].get("petitioners_arguments", ""),
            "respondent_arguments": issue_record["model_input"].get("respondents_arguments", ""),
            "question": query.get("question", ""),
            "split": "development",
            "query_status": "locked_dev",
            "top_k": 5,
            "use_graph": False,
        }
        off_rows.append(dict(common))
        on_row = dict(common)
        on_row["legal_issues"] = "\n".join(issue_suggestions)
        on_rows.append(on_row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    off_path = args.output_dir / "dev_issue_helper_off_queries.jsonl"
    on_path = args.output_dir / "dev_issue_helper_on_queries.jsonl"
    manifest_path = args.output_dir / "dev_issue_helper_ab_manifest.json"
    outputs = (off_path, on_path, manifest_path)
    if not args.overwrite and any(path.exists() for path in outputs):
        raise SystemExit("One or more A/B artifacts already exist; use --overwrite or a new output directory")
    for path, rows in ((off_path, off_rows), (on_path, on_rows)):
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "design": "paired 12-case dev comparison; only legal_issues differs",
        "split": "development_only",
        "case_count": len(off_rows),
        "adapter_run_sha256": sha256(args.adapter_run),
        "issue_helper_used_cases": used,
        "adapter_generation_failed_cases": failures,
        "helper_off_query_sha256": sha256(off_path),
        "helper_on_query_sha256": sha256(on_path),
        "shared_settings": {"model": "qwen38-27b", "prompt": "grounded-case-comparison-json-v8", "temperature": 0, "max_output_tokens": 2400, "top_k": 5, "graph": False},
        "note": "The issue helper is evaluated as a query supplement. This is not a randomized user study. Source-gold relevance labels and blind review are still required for quality claims.",
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
