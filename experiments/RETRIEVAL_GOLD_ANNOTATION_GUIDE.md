# Retrieval relevance annotation guide

Use `retrieval_gold_annotations.template.jsonl` to author relevance labels before looking at any system's retrieved results. Read the source judgment and question; identify Supreme Court precedents that materially help resolve the issue. Record stable case document IDs. Do not copy the model's top-ranked results into the gold set without independently verifying their relevance. Exclude authorities decided on or after `query_date`.

Two reviewers independently list relevant precedent IDs and explain close calls. Adjudicate their lists before calculating retrieval scores. Keep a case with no identifiable relevant precedent marked `unscorable` instead of assigning an empty gold list.

Once adjudicated, the IDs support Recall@k, Precision@k, mean reciprocal rank, and nDCG. These measure retrieval ranking only; they do not measure whether a generated legal claim is correct.
