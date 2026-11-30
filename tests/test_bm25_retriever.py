import json
import tempfile
import unittest
from pathlib import Path

from app.schemas import LegalQuery
from app.services.bm25_retriever import BM25Retriever


class BM25RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.chunks_path = root / "chunks.jsonl"
        self.cases_path = root / "cases.jsonl"
        chunks = [
            {"chunk_id": "1-a", "doc_id": "1", "case_name": "Case One", "text": "adverse possession owner permission"},
            {"chunk_id": "1-b", "doc_id": "1", "case_name": "Case One", "text": "adverse possession hostile animus owner"},
            {"chunk_id": "2-a", "doc_id": "2", "case_name": "Case Two", "text": "adverse possession hostile animus owner knowledge"},
            {"chunk_id": "3-a", "doc_id": "3", "case_name": "Case Three", "text": "adverse possession hostile owner"},
        ]
        cases = [
            {"doc_id": "1", "decision_date": "2000-01-01"},
            {"doc_id": "2", "decision_date": "2010-01-01"},
            {"doc_id": "3", "decision_date": "2020-01-01"},
        ]
        self.chunks_path.write_text("".join(json.dumps(row) + "\n" for row in chunks), encoding="utf-8")
        self.cases_path.write_text("".join(json.dumps(row) + "\n" for row in cases), encoding="utf-8")
        self.retriever = BM25Retriever(self.chunks_path, self.cases_path, query_mode="full_query")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_returns_one_best_passage_per_case_and_respects_historical_cutoff(self):
        results = self.retriever.retrieve(
            LegalQuery(full_query="adverse possession hostile animus", query_date="2015-01-01"),
            top_k=5,
        )
        self.assertEqual({passage.doc_id for passage in results}, {"1", "2"})
        self.assertEqual(len({passage.doc_id for passage in results}), len(results))
        case_one = next(passage for passage in results if passage.doc_id == "1")
        self.assertEqual(case_one.chunk_id, "1-b")

    def test_graph_retrieval_is_restricted_to_requested_cases(self):
        results = self.retriever.retrieve_for_doc_ids(
            LegalQuery(full_query="adverse possession hostile animus"), {"2", "3"}, top_k_per_doc=1
        )
        self.assertEqual({passage.doc_id for passage in results}, {"2", "3"})

    def test_targeted_context_returns_multiple_passages_per_case(self):
        results = self.retriever.retrieve_case_context(
            LegalQuery(full_query="adverse possession owner"), {"1"}, top_k_per_doc=2
        )
        self.assertEqual({passage.doc_id for passage in results}, {"1"})
        self.assertEqual(len(results), 2)
        self.assertEqual({passage.chunk_id for passage in results}, {"1-a", "1-b"})


if __name__ == "__main__":
    unittest.main()
