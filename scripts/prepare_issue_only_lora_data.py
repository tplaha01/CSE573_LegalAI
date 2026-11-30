"""Create issue-only LoRA training examples from the training split only.

This writes a new file and does not read or modify the held-out test split.
Run from any directory with:
    python scripts/prepare_issue_only_lora_data.py
"""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "experiments" / "training_audit"
SOURCE = AUDIT_DIR / "lora_train.jsonl"
OUTPUT = AUDIT_DIR / "lora_train_issue_only.jsonl"
SUMMARY = AUDIT_DIR / "lora_train_issue_only_summary.json"
ISSUE_ONLY_SYSTEM_PROMPT = (
    "Extract the legal issues raised by the supplied case record. Return only a valid JSON array. "
    "Each array item must be an object with exactly one key, legal_issue, whose value is a concise string. "
    "Do not add facts, case outcomes, conclusions, legal principles, rules, predicates, definitions, "
    "or citations. Do not infer a court holding from party arguments. Do not use Markdown fences."
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if not SOURCE.is_file():
        raise SystemExit(f"Training split not found: {SOURCE}")
    if OUTPUT.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {OUTPUT}")

    examples = 0
    issue_count = 0
    target_char_lengths = []
    with SOURCE.open("r", encoding="utf-8-sig") as source, OUTPUT.open("x", encoding="utf-8") as dest:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                messages = row["messages"]
                targets = json.loads(messages[-1]["content"])
            except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
                raise ValueError(f"Invalid training record at line {line_number}: {exc}") from exc

            if not isinstance(targets, list) or not targets:
                raise ValueError(f"Expected a nonempty target array at line {line_number}")
            issue_targets = []
            for issue_number, target in enumerate(targets, 1):
                if not isinstance(target, dict):
                    raise ValueError(f"Target {issue_number} at line {line_number} is not an object")
                issue = target.get("legal_issue")
                if not isinstance(issue, str) or not issue.strip():
                    raise ValueError(f"Target {issue_number} at line {line_number} has no legal_issue")
                issue_targets.append({"legal_issue": issue.strip()})

            messages = [dict(message) for message in messages]
            system_messages = [message for message in messages if message.get("role") == "system"]
            if system_messages:
                system_messages[0]["content"] = ISSUE_ONLY_SYSTEM_PROMPT
            else:
                messages.insert(0, {"role": "system", "content": ISSUE_ONLY_SYSTEM_PROMPT})
            messages[-1]["content"] = json.dumps(issue_targets, ensure_ascii=False)
            row["messages"] = messages

            serialized = json.dumps(row, ensure_ascii=False)
            dest.write(serialized + "\n")
            examples += 1
            issue_count += len(issue_targets)
            target_char_lengths.append(len(messages[-1]["content"]))

    summary = {
        "source": str(SOURCE.relative_to(ROOT)),
        "output": str(OUTPUT.relative_to(ROOT)),
        "split_used": "train only",
        "heldout_file_read_or_modified": False,
        "examples": examples,
        "issue_targets": issue_count,
        "target_schema": [{"legal_issue": "string"}],
        "median_target_characters": sorted(target_char_lengths)[(len(target_char_lengths) - 1) // 2],
        "output_sha256": sha256(OUTPUT),
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
