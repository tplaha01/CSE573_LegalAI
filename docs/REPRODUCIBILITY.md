# Reproducibility and artifact handling

## Version the inputs

For every reported result, record the Git commit, Python/dependency versions, source snapshot identifier and hashes, pipeline parameters, model IDs/revisions, retrieval settings, prompt version, and evaluation split/annotation version. Keep the manifest with the evaluation report. Do not rely on a folder name or document count as a dataset version.

The runtime release is a convenience bundle, not a replacement for recording provenance. The `legalai-runtime-2026-11-29` release includes a judgment dataset archive and a runtime-artifact archive. Record each downloaded asset's SHA-256, release tag, and unpacked manifest before use. Do not commit archives, extracted corpus data, FAISS indexes, model weights, or local secrets.

## Pipeline snapshots and splits

Keep source files read-only and store generated outputs in a versioned local snapshot outside Git when they are large. Preserve document IDs as strings and retain source/page/chunk provenance. Generate splits at the case level. Freeze the test set before tuning and exclude locked test queries and reviewer materials from all training, prompt iteration, threshold selection, and retrieval tuning.

Historical retrieval must exclude the query judgment and later decisions. Where only a year is known, same-year candidates should be excluded if their order is ambiguous; unknown or disputed dates cannot prove historical eligibility. Citation edges provide partial silver relevance labels only. A case that is not cited by the query judgment must not automatically be treated as irrelevant.

## Model and index manifests

For each classifier checkpoint or dense index, record:

- Source data snapshot/hash, record counts, and split manifest.
- Training or indexing code commit and complete command/configuration.
- Base model identifier and immutable revision, tokenizer revision, max sequence length, pooling method, and vector/index dimensions where applicable.
- Dependency/runtime versions and device details.
- Output artifact hashes and the exact evaluation inputs.

The dense retrieval service reads `index_manifest.json` for the tokenizer sequence length. Build and serve an index with matching model/tokenizer settings. Do not infer that the local runtime artifact is newest solely from a branch name; verify its release, source hash, and manifest.

## Evaluation discipline

Use independent source-gold labels for final claims. Keep retrieval metrics (Recall@K, MRR, nDCG), classification metrics (macro-F1 and per-class scores), issue extraction metrics, citation validity/support, and human-rated legal analysis separate. Report annotation agreement, coverage, and uncertainty. Quote presence is a mechanical check and not evidence that the generated proposition follows from the passage.

Do not use the earlier 73-case issue silver set as final evidence, and do not tune on locked test cases. The issue LoRA must be compared with base Qwen3-8B on identical party-argument inputs and independently reviewed labels before claiming improvement. If either adapter or classifier weights are missing, report the code seam/training source and mark inference unavailable.

## Setup checklist

1. Check out the intended commit and install the documented Python dependencies.
2. Download only authorized release assets; verify hashes and manifests.
3. Configure `.env` locally and confirm it is ignored by Git.
4. Run `GET /health`; capture the active component state and errors.
5. Run the pipeline validator and existing test suite.
6. Run only the evaluation protocol matching the claim being made; preserve untouched locked test materials.
7. Archive the sanitized run manifest and metrics, not private query text, credentials, reviewer identities, or restricted corpus data.
