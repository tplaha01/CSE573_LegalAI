# Script inventory

Run scripts from the repository root. Check each script's `--help` and inspect local input/output paths before use; scripts do not download private datasets implicitly.

## Build and validate

- `scripts/run_pipeline.py` / `src/agentic_law_data.pipeline`: normalize source metadata, extract judgment text, create chunks/sentences, splits, and graph artifacts.
- `scripts/validate_outputs.py`: validate a generated snapshot.
- `scripts/prepare_supreme_court_dataset.py`: prepare the supplied judgment corpus for the pipeline.
- `scripts/build_runtime_artifacts.py`: package the local runtime bundle.
- `scripts/validate_citations.py`: validate citation artifact consistency.

## Retrieval and application evaluation

- `scripts/create_retrieval_gold_template.py`, `scripts/summarize_retrieval_eval.py`: create/review and score retrieval judgments.
- `scripts/run_readiness_eval.py`, `scripts/sample_readiness_candidates.py`, `scripts/summarize_readiness_eval.py`: supervised development-readiness workflow.
- `scripts/compare_retriever_query_weighting.py`: exploratory retrieval query weighting comparison.
- `scripts/diagnose_captured_generations.py`, `scripts/probe_generation_response.py`, `scripts/summarize_generation_comparison.py`: generation diagnostics; not standalone legal-quality evaluation.

## Issue extraction research

The `audit_*issue*`, `prepare_*issue*`, `create_issue_gold_template.py`, `make_issue_review_sheets.py`, `refine_dev_issue_gold_single_review.py`, `score_dev_issue_semantic_single_review.py`, and `summarize_issue_*` scripts support data audit and development annotation. Training helpers are `prepare_lora_data.py`, `prepare_issue_only_lora_data.py`, and `train_lora.py`; corresponding `.slurm` files are cluster job templates. They require separately provisioned source data, model access, and an approved split. Do not run against locked test cases or overwrite reviewer materials.

## Classification

`scripts/evaluate_rhetorical_roles_silver.py` is explicitly a silver-label diagnostic. It is not evidence of a validated classifier. The current classifier training implementation is in `models/classical_model_bm25.py`.

Generated outputs, reviewer files, credentials, raw corpora, and locked evaluation queries are not source artifacts and must remain excluded from Git.
