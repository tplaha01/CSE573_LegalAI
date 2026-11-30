# Maintainer handoff

Start with the root [README](README.md), [architecture](docs/ARCHITECTURE.md), and [reproducibility guide](docs/REPRODUCIBILITY.md). The detailed data contracts remain in [`docs/HANDOFF.md`](docs/HANDOFF.md).

## Current integration

- `main` includes the latest `origin/main` classifier/data-pipeline work, `origin/anushka/rag` dense-index work, and `origin/taran/main` app integration, followed by the local integration layer.
- The app uses processed-chunk BM25, InLegalBERT/FAISS, optional full-text BM25, reciprocal-rank fusion, and citation-graph expansion when their runtime artifacts and dependencies load. Inspect `GET /health`; do not infer component availability from source code alone.
- `qwen38-27b` remains the separate full-answer model configuration. Qwen3-8B LoRA issue extraction is a separately disabled feature pending adapter weights and a configured inference provider.
- The rhetorical-role classifier is training code only. No trained classifier weights or app-serving path are included.

## Data contracts to preserve

- Use `doc_id` as a string across cases, chunks, passage metadata, and graph nodes.
- Preserve source, page, chunk, and citation provenance through every transformation.
- Citation graph edges point from citing case to cited resource; a reported link does not prove reliance.
- Keep temporal filtering strict and split by case. Citation-derived labels are incomplete silver relevance labels.
- Keep query/reviewer material and locked test inputs out of training, prompt tuning, and retrieval tuning.

## Local assets and secrets

Runtime corpora, PDFs, processed data, dense indexes, classifier/adapter weights, and `.env` files are local or release assets; they are not source files. Never add credentials, raw confidential case material, locked test queries, or reviewer identities to Git. Verify the release tag, SHA-256, and artifact manifest before reporting results from a runtime bundle.
