#!/usr/bin/env python3
"""Create blinded issue-match worksheets after independent gold labels are frozen."""
import argparse
import json
import random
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


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def output_issues(row):
    validation = row.get("validation") or {}
    generation = row.get("generation") or {}
    if not validation.get("valid"):
        status = "invalid_or_truncated"
        issues = []
    else:
        status = "valid"
        payload = json.loads(row["generated"])
        issues = [item["legal_issue"] for item in payload]
    return {"status": status, "issues": issues, "hit_token_limit": bool(generation.get("hit_token_limit"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True, help="Source-reviewed issue annotations with adjudicated.gold_issues")
    parser.add_argument("--reviewer1", type=Path, required=True)
    parser.add_argument("--reviewer2", type=Path, required=True)
    parser.add_argument("--adjudication", type=Path, required=True)
    parser.add_argument("--system-key", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=57382564)
    args = parser.parse_args()

    base = read_jsonl(args.base)
    adapter = read_jsonl(args.adapter)
    gold = read_jsonl(args.gold)
    if set(base) != set(adapter) or set(base) != set(gold):
        raise SystemExit("Base, adapter, and gold files must contain the same sample IDs")
    for sample_id, row in gold.items():
        adjudicated = row.get("adjudicated") or {}
        if not adjudicated.get("unscorable") and not adjudicated.get("gold_issues"):
            raise SystemExit(f"{sample_id}: source gold labels are not adjudicated")

    labels = ["A", "B"]
    random.Random(args.seed).shuffle(labels)
    key = {labels[0]: "base", labels[1]: "adapter"}
    by_system = {"base": base, "adapter": adapter}
    reviewer_rows = []
    adjudication_rows = []
    for sample_id in sorted(gold):
        annotation = gold[sample_id]["adjudicated"]
        systems = {}
        for blind_label, system_name in key.items():
            systems[blind_label] = output_issues(by_system[system_name][sample_id])
        reviewer_rows.append({
            "sample_id": sample_id,
            "doc_id": gold[sample_id].get("doc_id"),
            "gold_issues": annotation.get("gold_issues", []),
            "gold_unscorable": bool(annotation.get("unscorable")),
            "systems": systems,
            "matches_A": [],
            "matches_B": [],
            "reviewer_id": "",
            "notes": "",
        })
        adjudication_rows.append({
            "sample_id": sample_id,
            "doc_id": gold[sample_id].get("doc_id"),
            "gold_issues": annotation.get("gold_issues", []),
            "gold_unscorable": bool(annotation.get("unscorable")),
            "adjudicated_matches_A": [],
            "adjudicated_matches_B": [],
            "reviewer_1_matches_A": [],
            "reviewer_1_matches_B": [],
            "reviewer_2_matches_A": [],
            "reviewer_2_matches_B": [],
            "notes": "",
        })

    if any(path.exists() for path in (args.reviewer1, args.reviewer2, args.adjudication, args.system_key)):
        raise SystemExit("One or more output files already exist; refusing to overwrite")
    write_jsonl(args.reviewer1, reviewer_rows)
    write_jsonl(args.reviewer2, reviewer_rows)
    write_jsonl(args.adjudication, adjudication_rows)
    args.system_key.parent.mkdir(parents=True, exist_ok=True)
    args.system_key.write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    print(f"Created blinded worksheets for {len(reviewer_rows)} cases; system mapping is in {args.system_key}")


if __name__ == "__main__":
    main()
