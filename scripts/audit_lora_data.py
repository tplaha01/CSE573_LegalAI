"""Audit TA legal records before preparing any fine-tuning examples.

Run from the repository root with Python 3.11+: python scripts/audit_lora_data.py
The report contains aggregates only; source texts and credentials are never copied.
"""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = Path(__file__).resolve().parents[3]
DATA = WORKSPACE / "supreme_court_judgments-20261128T034915Z-1-003" / "supreme_court_judgments"
LAND = DATA / "dataset_land_dispute"
IRAC = DATA / "irac issues"


def audit_land():
    path = LAND / "land 2 (1).jsonl"
    rows, ids, duplicate_ids = 0, set(), 0
    fields = Counter()
    lengths = Counter()
    statuses = Counter()
    split = Counter()
    for line in path.open(encoding="utf-8-sig"):
        if not line.strip():
            continue
        row = json.loads(line)
        rows += 1
        ident = str(row.get("doc_id") or "").strip()
        if not ident:
            fields["missing_doc_id"] += 1
        elif ident in ids:
            duplicate_ids += 1
        ids.add(ident)
        statuses[str(row.get("status") or "missing")] += 1
        for field in ("facts", "issues", "petitioners_arguments", "respondents_arguments",
                      "analysis_of_the_law", "precedent_analysis", "courts_reasoning", "conclusion"):
            value = row.get(field)
            if isinstance(value, str) and value.strip():
                fields[field] += 1
                lengths[field] += len(value.strip())
        split[str(row.get("split") or row.get("partition") or "not_provided")] += 1
    result = {"rows": rows, "unique_doc_ids": len(ids - {""}), "duplicate_doc_id_rows": duplicate_ids,
              "statuses": statuses, "explicit_splits": split, "nonempty_fields": fields,
              "mean_chars_when_present": {k: round(lengths[k] / fields[k]) for k in lengths}}
    return result


def audit_irac():
    counts, fields, statuses, labels = Counter(), Counter(), Counter(), Counter()
    issue_counts, issue_fields = Counter(), Counter()
    target_quality = Counter()
    doc_ids = {}
    ids_by_split = {}
    for split in ("train", "test"):
        ids = set()
        for path in (IRAC / split).glob("*.json"):
            counts[split] += 1
            try:
                row = json.loads(path.read_text(encoding="utf-8-sig"))
            except (ValueError, OSError):
                counts["invalid_json"] += 1
                continue
            ident = str(row.get("doc_id") or path.stem).removeprefix("case_")
            ids.add(ident)
            doc_ids[ident] = row
            statuses[str(row.get("status") or "missing")] += 1
            for key, value in row.items():
                if isinstance(value, str) and value.strip():
                    fields[key] += 1
            issues = row.get("issues")
            if isinstance(issues, list):
                issue_counts[f"{split}_cases_with_issues"] += bool(issues)
                issue_counts[f"{split}_issue_items"] += len(issues)
                for issue in issues:
                    if isinstance(issue, dict):
                        required = ("legal_issue", "conclusion", "legal_principle", "rule", "predicates")
                        target_quality["issue_objects"] += 1
                        for key in required:
                            target_quality[f"has_{key}"] += issue.get(key) not in (None, "", [], {})
                        rule = issue.get("rule")
                        target_quality["rule_shape_valid"] += isinstance(rule, dict) and bool(rule.get("if")) and bool(rule.get("then"))
                        target_quality["predicates_shape_valid"] += isinstance(issue.get("predicates"), dict) and bool(issue.get("predicates"))
                        target_quality["empty_or_short_conclusion_lt_40"] += len(str(issue.get("conclusion") or "").strip()) < 40
                        for key, value in issue.items():
                            if value not in (None, "", [], {}):
                                issue_fields[key] += 1
        ids_by_split[split] = ids
    for ident, row in doc_ids.items():
        # Values inside these objects form the potential supervised targets.
        for issue in row.get("issues", []) if isinstance(row.get("issues"), list) else []:
            for key in ("conclusion", "legal_principle", "rule", "predicates", "precedents"):
                if issue.get(key) not in (None, "", [], {}):
                    labels[key] += 1
    return {"json_files": counts, "unique_ids": {k: len(v) for k, v in ids_by_split.items()},
            "train_test_id_overlap": len(ids_by_split["train"] & ids_by_split["test"]),
            "statuses": statuses, "nonempty_top_level_fields": fields, "issue_counts": issue_counts,
            "nonempty_issue_fields": issue_fields, "potential_target_coverage": labels,
            "automatic_target_shape_checks": target_quality}


def audit_index():
    path = IRAC / "index.csv"
    splits, ids = Counter(), Counter()
    split_ids = {"train": set(), "test": set()}
    rows = 0
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                rows += 1
                splits[row.get("split") or "missing"] += 1
                ident = str(row.get("doc_id") or "").replace("case_", "")
                ids[ident] += 1
                if row.get("split") in split_ids:
                    split_ids[row["split"]].add(ident)
    ann_train = {p.stem for p in (IRAC / "train").glob("*.json")}
    ann_test = {p.stem for p in (IRAC / "test").glob("*.json")}
    return {"rows": rows, "split_counts": splits, "duplicate_doc_ids": sum(n > 1 for n in ids.values()),
            "annotation_id_coverage": {"train_annotations_in_index_train": len(ann_train & split_ids["train"]),
                                       "train_annotations_in_index_test": len(ann_train & split_ids["test"]),
                                       "test_annotations_in_index_test": len(ann_test & split_ids["test"]),
                                       "test_annotations_in_index_train": len(ann_test & split_ids["train"])}}


if __name__ == "__main__":
    report = {"dataset_root": str(DATA), "land_records": audit_land(), "irac": audit_irac(), "irac_index": audit_index(),
              "training_readiness": {"task": "pending audit and label review", "fine_tuned_model_created": False}}
    out = ROOT / "experiments" / "training_audit" / "data_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=dict), encoding="utf-8")
    print(json.dumps(report, indent=2, default=dict))
    print(f"Saved aggregate report: {out}")
