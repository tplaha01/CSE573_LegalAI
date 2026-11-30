import csv
from datetime import date
import tempfile
import unittest
from pathlib import Path

from app.schemas import LegalQuery, Passage
from app.services.dataset_retriever import (
    DatasetRetriever,
    _row_decision_metadata,
    _row_title,
    load_csv_passages,
)


class CorpusDateTests(unittest.TestCase):
    def test_returns_best_matching_passage_per_case_before_case_ranking(self):
        retriever = DatasetRetriever([
            Passage(
                chunk_id="a:1", doc_id="a", case_name="A v B",
                text="adverse owner possession",
            ),
            Passage(
                chunk_id="a:2", doc_id="a", case_name="A v B",
                text="adverse possession hostile animus to the knowledge of the owner",
            ),
            Passage(
                chunk_id="b:1", doc_id="b", case_name="C v D",
                text="adverse possession hostile animus",
            ),
        ])
        results = retriever.retrieve(LegalQuery(full_query="adverse possession hostile animus"), top_k=5)
        self.assertEqual(len({passage.doc_id for passage in results}), len(results))
        self.assertEqual(next(p.chunk_id for p in results if p.doc_id == "a"), "a:2")

    def test_consistent_title_header_and_year_produce_exact_date(self):
        row = {
            "year": "1950",
            "title_year": "1950",
            "text": "A v B on 14 March, 1950\nDATE OF JUDGMENT14/03/1950",
        }
        resolved, source, conflict = _row_decision_metadata(row)
        self.assertEqual(resolved, date(1950, 3, 14))
        self.assertFalse(conflict)
        self.assertIn(source, {"case_title", "judgment_header"})

    def test_title_header_disagreement_fails_closed(self):
        row = {
            "year": "1950",
            "text": "A v B on 14 March, 1950\nDATE OF JUDGMENT15/03/1950",
        }
        resolved, source, conflict = _row_decision_metadata(row)
        self.assertIsNone(resolved)
        self.assertEqual(source, "conflicting_metadata")
        self.assertTrue(conflict)

    def test_wrapped_case_title_rejoins_decision_date(self):
        row = {"text": "A v B on\n14 March, 1950\nEquivalent citations: ..."}
        self.assertEqual(_row_title(row), "A v B on 14 March, 1950")

    def test_conflicting_dates_are_not_recovered_from_title_during_retrieval(self):
        retriever = DatasetRetriever([
            Passage(
                chunk_id="bad:1", doc_id="bad",
                case_name="A v B on 1 January, 2000",
                text="land acquisition compensation market value evidence",
                decision_date_conflict=True,
            ),
            Passage(
                chunk_id="good:1", doc_id="good",
                case_name="C v D on 1 January, 1999",
                text="land acquisition compensation market value evidence",
                decision_date=date(1999, 1, 1),
            ),
        ])
        results = retriever.retrieve(
            LegalQuery(full_query="land acquisition compensation market value", query_date="2010-01-01"),
            top_k=5,
        )
        self.assertEqual([passage.doc_id for passage in results], ["good"])


class CsvSizeTests(unittest.TestCase):
    def test_loader_accepts_judgment_fields_above_csv_default_limit(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "cases.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["doc_id", "year", "text_status", "text"])
                writer.writeheader()
                writer.writerow({
                    "doc_id": "123",
                    "year": "2000",
                    "text_status": "ok",
                    "text": "Judgment text. " + ("evidence " * 20_000),
                })
            passages = load_csv_passages(path, limit=1)
            self.assertGreater(len(passages), 1)
            self.assertEqual(passages[0].doc_id, "123")
            self.assertEqual(passages[0].decision_date_source, "year_metadata")


if __name__ == "__main__":
    unittest.main()
