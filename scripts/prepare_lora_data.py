"""Prepare case-level LoRA chat records from audited TA annotations.

Inputs contain only party/background fields. Model-generated structured issue
annotations are targets. Court prose is never included in the prompt. These
are silver targets and require human spot review before training.
"""
import json
from pathlib import Path

from audit_lora_data import DATA, IRAC, ROOT

LAND_FILE = DATA / "dataset_land_dispute" / "land 2 (1).jsonl"
OUT = ROOT / "experiments" / "training_audit"


def main():
    cases = {}
    with LAND_FILE.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                ident = str(row.get("doc_id") or "").removeprefix("case_")
                if ident:
                    cases[ident] = row

    summary = {"train": {"examples": 0, "skipped_no_party_input": 0, "skipped_no_target": 0},
               "test": {"examples": 0, "skipped_no_party_input": 0, "skipped_no_target": 0}}
    for split in ("train", "test"):
        output = OUT / f"lora_{split}.jsonl"
        with output.open("w", encoding="utf-8") as target_file:
            for source in sorted((IRAC / split).glob("*.json")):
                annotation = json.loads(source.read_text(encoding="utf-8-sig"))
                ident = str(annotation.get("doc_id") or source.stem).removeprefix("case_")
                case = cases.get(ident)
                if not case:
                    summary[split]["skipped_no_party_input"] += 1
                    continue
                # Do not use facts/issues fields here: audit samples show they
                # sometimes contain court-written narrative and conclusions.
                # Restrict training input to explicitly attributed arguments.
                party_fields = {
                    "case_id": ident,
                    "case_title": case.get("title", ""),
                    "petitioners_arguments": case.get("petitioners_arguments", ""),
                    "respondents_arguments": case.get("respondents_arguments", ""),
                }
                if not any(len(str(party_fields[k]).strip()) >= 80 for k in ("petitioners_arguments", "respondents_arguments")):
                    summary[split]["skipped_no_party_input"] += 1
                    continue
                issues = annotation.get("issues")
                if not isinstance(issues, list) or not issues:
                    summary[split]["skipped_no_target"] += 1
                    continue
                # Keep target schema narrowly defined; omit unsupported citation claims.
                outputs = []
                for issue in issues:
                    if not isinstance(issue, dict):
                        continue
                    outputs.append({key: issue[key] for key in
                                    ("legal_issue", "material_facts", "conclusion", "legal_principle", "rule", "predicates", "definition")
                                    if key in issue})
                if not outputs:
                    summary[split]["skipped_no_target"] += 1
                    continue
                record = {
                    "doc_id": ident,
                    "messages": [
                        {"role": "system", "content": (
                            "Produce a structured Indian-law issue analysis from the supplied party/background record. "
                            "Keep allegations attributed to the party that made them; do not present them as established facts. "
                            "Separate issue, reported facts, court conclusion, legal principle, and rule. "
                            "Do not invent citations or details absent from the input. This is research support, not legal advice."
                        )},
                        {"role": "user", "content": json.dumps(party_fields, ensure_ascii=False)},
                        {"role": "assistant", "content": json.dumps(outputs, ensure_ascii=False)},
                    ],
                    "provenance": {"target_source": "TA IRAC annotation", "target_status": annotation.get("status", "unknown"),
                                   "target_model": annotation.get("model", "unknown"), "split": split},
                }
                target_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                summary[split]["examples"] += 1
    (OUT / "lora_preparation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Targets are silver/model-generated annotations; review samples before fine-tuning.")


if __name__ == "__main__":
    main()
