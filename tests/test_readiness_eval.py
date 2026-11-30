import contextlib
import hashlib
import io
import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from scripts import run_readiness_eval
from scripts.run_readiness_eval import adjudication_row, human_review_row, load_queries


class HumanReviewWorksheetTests(unittest.TestCase):
    def test_two_reviewers_have_independent_rating_fields(self):
        response = {
            "run_metadata": {
                "model": "research-model",
                "generation_mode": "llm",
                "citation_metadata_validation": "passed",
                "claim_anchor_validation": "passed",
            },
        }
        reviewer_1 = human_review_row("run-1", "sample-1", "query-hash", response, "reviewer_1")
        reviewer_2 = human_review_row("run-1", "sample-1", "query-hash", response, "reviewer_2")
        reviewer_1["claim_reviews"].append({"rating": "unsupported"})
        reviewer_1["claim_review_template"]["claim_text"] = "Claim A"
        self.assertEqual(reviewer_2["claim_reviews"], [])
        self.assertEqual(reviewer_2["claim_review_template"]["claim_text"], "")
        self.assertEqual(reviewer_1["query_set_sha256"], "query-hash")
        self.assertNotIn("reviewer_2", reviewer_1)
        self.assertEqual(adjudication_row("run-1", "sample-1", "query-hash")["disagreements"], [])

    def test_query_loader_requires_case_identity_and_exact_date(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "queries.jsonl"
            path.write_text(json.dumps({
                "sample_id": "sample-1",
                "doc_id": 123,
                "query_date": "2000-01-02",
                "question": "How is land value assessed?",
            }) + "\n", encoding="utf-8")
            queries = load_queries(path)
            self.assertEqual(queries[0][1]["query_doc_id"], "123")
            self.assertEqual(queries[0][1]["query_date"], "2000-01-02")

            path.write_text(json.dumps({
                "sample_id": "sample-1",
                "doc_id": 123,
                "question": "How is land value assessed?",
            }) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "query_date"):
                load_queries(path)

    def test_query_loader_rejects_duplicate_case_ids(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "queries.jsonl"
            rows = [
                {"sample_id": f"sample-{i}", "doc_id": 123, "query_date": "2000-01-02", "question": "question"}
                for i in (1, 2)
            ]
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate query case ID"):
                load_queries(path)

    def test_runner_writes_separate_review_files_and_records_query_hash(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "queries.jsonl"
            output_path = root / "run.jsonl"
            input_bytes = (json.dumps({
                "sample_id": "case-123",
                "doc_id": "123",
                "query_date": "2000-01-02",
                "question": "How is land value assessed?",
            }) + "\n").encode("utf-8")
            input_path.write_bytes(input_bytes)
            health = {"status": "ok", "llm_configured": False, "llm_client_installed": False}
            response = {
                "run_metadata": {
                    "model": None,
                    "generation_mode": "extractive",
                    "citation_metadata_validation": "passed",
                    "claim_anchor_validation": "not-requested",
                },
                "analysis": "Evidence only",
            }
            argv = ["run_readiness_eval.py", "--input", str(input_path), "--output", str(output_path)]
            with patch("sys.argv", argv), patch.object(run_readiness_eval, "request_json", side_effect=[health, response]) as request_mock:
                with contextlib.redirect_stdout(io.StringIO()):
                    status = run_readiness_eval.main()

            self.assertEqual(status, 0)
            run_row = json.loads(output_path.read_text(encoding="utf-8").splitlines()[0])
            query_hash = hashlib.sha256(input_bytes).hexdigest()
            self.assertEqual(run_row["query_set_sha256"], query_hash)
            api_payload = request_mock.call_args_list[1].args[1]
            self.assertFalse(api_payload["use_llm"])
            self.assertFalse(api_payload["include_raw_output"])
            manifest = json.loads((root / "run.jsonl.manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["completed_samples"], 1)
            self.assertEqual(manifest["query_set_sha256"], query_hash)
            reviewer_paths = [
                root / "run.human_review.reviewer1.jsonl",
                root / "run.human_review.reviewer2.jsonl",
                root / "run.human_review.adjudication.jsonl",
            ]
            reviewer_1 = json.loads(reviewer_paths[0].read_text(encoding="utf-8").splitlines()[0])
            reviewer_2 = json.loads(reviewer_paths[1].read_text(encoding="utf-8").splitlines()[0])
            adjudication = json.loads(reviewer_paths[2].read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(reviewer_1["reviewer_slot"], "reviewer_1")
            self.assertEqual(reviewer_2["reviewer_slot"], "reviewer_2")
            self.assertNotIn("reviewer_2", reviewer_1)
            self.assertEqual(adjudication["query_set_sha256"], query_hash)


if __name__ == "__main__":
    unittest.main()
