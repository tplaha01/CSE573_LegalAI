#!/usr/bin/env python3
"""Build the shared processed snapshot and citation graph for the app.

This command intentionally fails when the approved citation metadata is absent;
it never creates placeholder graph nodes or edges.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentic_law_data.graph import Graph
from agentic_law_data.pipeline import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--pdf-root", type=Path)
    parser.add_argument("--pdf-manifest", type=Path)
    parser.add_argument("--cutoff-year", type=int, default=2018)
    parser.add_argument("--refresh-splits", action="store_true")
    args = parser.parse_args(argv)

    if not args.raw_dir.is_dir():
        parser.error(
            f"Missing approved raw metadata directory: {args.raw_dir}. "
            "Provide the workbook and citations*.json files before building the graph."
        )

    report = run(
        args.raw_dir,
        args.out_dir,
        args.pdf_root,
        args.pdf_manifest,
        cutoff_year=args.cutoff_year,
        refresh_splits=args.refresh_splits,
    )
    graph = Graph.from_directory(args.out_dir / "graph")
    summary = {
        "status": "built",
        "processed_dir": str(args.out_dir),
        "graph_nodes": len(graph.nodes),
        "graph_edges": sum(len(neighbors) for neighbors in graph.outgoing.values()),
        "cases_with_text": report["text"]["cases_with_text"],
        "chunks": report["text"]["chunks"],
        "cutoff_year": args.cutoff_year,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
