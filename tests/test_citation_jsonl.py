"""Regression tests for the supplied land-dispute citation JSONL schema."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_law_data.normalize import load_metadata, read_citation_records


class CitationJsonlTests(unittest.TestCase):
    def test_new_schema_preserves_source_fields_and_citation_direction(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            book = Workbook()
            book.active.append(["filename", "year", "path", "url", "doc id", "is_land_property_dispute"])
            filename = "A_vs_B_on_16_May_2024_1.PDF"
            book.active.append([filename, 2024, f"2024/{filename}", "https://indiankanoon.org/doc/1/", 1, "yes"])
            book.save(root / "cases_land_disputes.xlsx")
            recent = {"doc_id": 1, "title": "A vs B on 16 May, 2024", "url": "https://indiankanoon.org/doc/1/",
                      "cites": [{"tid": 2, "title": "C v. D"}], "cited_by": [{"tid": 3, "title": "E vs F"}]}
            earlier = {"doc_id": 2, "title": "C vs D on 14 November, 1950",
                       "url": "https://indiankanoon.org/doc/2/", "cited_by": [{"tid": 1, "title": "A vs B"}]}
            path = root / "citations_land_dispute.jsonl"
            path.write_text(f"{json.dumps(recent)}\n\n{json.dumps(earlier)}\n", encoding="utf-8")

            cases, references, issues, inputs, counts = load_metadata(root)

        self.assertEqual(issues, [])
        self.assertEqual(counts["citation_rows"], 2)
        self.assertEqual(counts["land_citation_overlap"], 1)
        self.assertEqual(counts["precedent_mentions"], 1)
        self.assertEqual(counts["cited_by_mentions"], 2)
        self.assertEqual(inputs[1]["rows"], 2)
        self.assertEqual(cases[1]["decision_date"], "1950-11-14")
        self.assertEqual(cases[1]["source_records"][0]["jsonl_line"], 3)
        by_edge = {(edge["source_id"], edge["target_id"]): edge for edge in references}
        self.assertEqual(set(by_edge), {("1", "2"), ("3", "1")})
        edge = by_edge[("1", "2")]
        self.assertEqual(edge["reference_sources"], ["cited_by", "precedents"])
        self.assertEqual(edge["occurrences"], 2)
        self.assertEqual([(row["field"], row["json_index"], row["jsonl_line"]) for row in edge["source_records"]],
                         [("cites", 0, 1), ("cited_by", 2, 3)])
        self.assertEqual(edge["source_records"][0]["raw_source_label"], recent["title"])
        self.assertEqual(edge["source_records"][0]["raw_reference_label"], recent["cites"][0]["title"])

    def test_malformed_jsonl_reports_original_line_number(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "citations_land_dispute.jsonl"
            path.write_text("{}\n\n{invalid}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"citations_land_dispute\.jsonl at line 3"):
                read_citation_records(path)


if __name__ == "__main__":
    unittest.main()
