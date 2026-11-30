import json
import tempfile
import unittest
from pathlib import Path

from app.schemas import LegalQuery
from app.services.bm25_retriever import BM25Retriever


class PhraseRetrievalTest(unittest.TestCase):
    def test_phrase_rerank_respects_eligibility_and_separates_equal_bags(self):
        with tempfile.TemporaryDirectory() as directory:
            chunks = Path(directory) / "chunks.jsonl"
            cases = Path(directory) / "cases.jsonl"
            texts = ["adverse possession tenancy", "adverse tenancy possession",
                     "adverse possession tenancy", "adverse possession tenancy"]
            chunks.write_text("\n".join(json.dumps({"doc_id": str(i), "text": text})
                                        for i, text in enumerate(texts)), encoding="utf-8")
            cases.write_text("\n".join(json.dumps({"doc_id": str(i), "decision_date": day})
                                       for i, day in enumerate(["1990-01-01", "1990-01-01",
                                                                "2001-01-01", "1989-01-01"])), encoding="utf-8")
            query = LegalQuery(full_query="adverse possession", query_doc_id="3", query_date="2000-01-01")
            model = BM25Retriever(chunks, cases)
            self.assertEqual([p.doc_id for p in model.retrieve(query, 5)], ["0", "1"])
            model.phrase_rerank = False
            self.assertEqual([p.doc_id for p in model.retrieve(query, 5)], ["1", "0"])
