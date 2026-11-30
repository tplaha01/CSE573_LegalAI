#!/usr/bin/env python3
"""Score one issue-generation run against its supplied silver text labels."""
import argparse
import json
from pathlib import Path

from summarize_issue_eval import read_jsonl, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = read_jsonl(args.run)
    payload = {
        "interpretation": (
            "Diagnostic exact normalized string match against the supplied silver reference labels. "
            "These labels are not independent source-gold annotations; this is not semantic issue accuracy."
        ),
        "run": str(args.run),
        "scores": summarize(rows, "adapter against silver references"),
        "base_model_comparison": "not_available",
        "source_gold_semantic_f1": "not_available",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
