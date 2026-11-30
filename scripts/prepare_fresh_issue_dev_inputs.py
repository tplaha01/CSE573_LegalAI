#!/usr/bin/env python3
"""Make model-output-free party-argument inputs for the fresh issue dev split."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "experiments/evaluation_pilot"
GOLD_TEMPLATE = PILOT / "issue_gold_annotations.template.jsonl"
OUTPUT = PILOT / "issue_development_model_inputs_v2.jsonl"
MANIFEST = PILOT / "issue_development_model_inputs_v2.manifest.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    rows = []
    for line_number, line in enumerate(GOLD_TEMPLATE.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") != "development":
            continue
        model_input = row["model_input"]
        user = {
            "case_id": model_input["case_id"],
            "case_title": model_input["case_title"],
            "petitioners_arguments": model_input["petitioners_arguments"],
            "respondents_arguments": model_input["respondents_arguments"],
        }
        rows.append({
            "sample_id": row["sample_id"],
            "doc_id": str(row["doc_id"]),
            "split": "development",
            "messages": [
                {"role": "system", "content": "Issue-only extraction from party-attributed arguments."},
                {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
            ],
            "reference": None,
        })
    if not rows:
        raise SystemExit("No issue-extraction development cases found")
    if OUTPUT.exists() or MANIFEST.exists():
        raise SystemExit("Issue dev input artifact already exists; refusing to overwrite")
    with OUTPUT.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "split": "development_only",
        "count": len(rows),
        "sample_ids": [row["sample_id"] for row in rows],
        "input_sha256": sha256(OUTPUT),
        "source_annotation_template_sha256": sha256(GOLD_TEMPLATE),
        "contains_model_outputs": False,
        "contains_gold_issue_labels": False,
        "model_input_policy": "case title plus party-attributed arguments only; judgment reasoning and court conclusion excluded",
        "decode_settings": {"do_sample": False, "max_new_tokens": 1024, "thinking_enabled": False},
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
