#!/usr/bin/env python3
"""Recheck captured raw model outputs against the current response validator."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.llm import GroundedLLM  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    validator = GroundedLLM()
    counts = {"accepted": 0, "invalid": 0, "empty": 0, "unparseable": 0}
    with args.run.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            response = row.get("response") or {}
            raw = response.get("raw_model_output") or ""
            if not raw:
                counts["empty"] += 1
                continue
            evidence = [
                {"citation_id": citation["citation_id"], "text": citation["supporting_text"]}
                for citation in response.get("citations", [])
            ]
            try:
                validator._render_validated(raw, evidence)
            except json.JSONDecodeError as exc:
                counts["unparseable"] += 1
                print(f"{row['sample_id']}: JSON parse failure: {exc.msg}")
            except ValueError as exc:
                counts["invalid"] += 1
                print(f"{row['sample_id']}: {exc}")
            else:
                counts["accepted"] += 1
                print(f"{row['sample_id']}: passes current output/quote validator")
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
