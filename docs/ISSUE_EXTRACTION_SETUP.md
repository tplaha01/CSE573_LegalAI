# Optional issue-extraction feature

The app includes a separate `POST /api/extract-issues` provider seam for the issue-only Qwen3-8B LoRA trained in Sol job `2671911`. It is separate from the full-answer model (`qwen38-27b`) and cannot be used to generate research answers, holdings, conclusions, citations, or advice.

## Current state

Issue extraction is disabled until local adapter weights and a compatible CUDA runtime are configured. `/api/extract-issues/status` and `/health` report availability. When unavailable, the UI keeps “Suggest issues from arguments” disabled, explains why, and leaves manual issue entry and case search available. No inference is simulated.

The prior adapter diagnostic (30/73 schema-valid; 43/73 token-limit hits) is not quality evidence. Do not treat the adapter as better than base Qwen3-8B without a paired run on identical party-argument inputs and independently reviewed, source-based gold labels. The old 73-case silver set is not a final evaluation set; never tune on the locked test cases.

## To enable local inference

1. Copy the completed adapter directory from Sol to a local, access-controlled path. It must contain `adapter_config.json` and `adapter_model.safetensors` (or `adapter_model.bin`). The training output is documented as `~/legalai-Lora/legal-qwen3-lora/`.
2. Provide access to the base model `Qwen/Qwen3-8B`, preferably with an immutable Hugging Face revision. The LoRA alone is not a standalone model.
3. Use a CUDA-capable environment with a CUDA-matched PyTorch build and install `requirements-issue-extraction.txt`. Qwen3-8B needs GPU memory sufficient for the base weights plus runtime overhead.
4. Set the issue-only environment values in `.env`; do not use or change `OPENAI_BASE_URL` or `LEGAL_AI_LLM_MODEL` for this feature:

   ```dotenv
   LEGAL_AI_ISSUE_EXTRACTION_ENABLED=true
   LEGAL_AI_ISSUE_BASE_MODEL=Qwen/Qwen3-8B
   LEGAL_AI_ISSUE_BASE_REVISION=<immutable-model-revision>
   LEGAL_AI_ISSUE_ADAPTER_PATH=<local-adapter-directory>
   LEGAL_AI_ISSUE_ADAPTER_REVISION=<release-tag-or-sha256>
   LEGAL_AI_ISSUE_MAX_NEW_TOKENS=768
   ```

The app hashes adapter weights when no explicit adapter revision is provided. It logs model/base revision, adapter revision/hash, prompt version, token cap, and success/failure metadata without logging case inputs, outputs, or secrets.

## User flow and limits

The request accepts only `case_title`, `petitioners_arguments`, and `respondents_arguments`; extra fields are rejected. The result must be a nonempty JSON array of up to 12 objects containing only a nonempty `legal_issue` string. Truncated, malformed, empty, or over-limit output is rejected. The suggestions are editable and remain separate from the search form until the user accepts them. Acceptance appends them to the existing `legal_issues` field; discard leaves that field unchanged.

This is an issue-extraction tool only. Evaluate its issue quality separately from retrieval relevance and full-answer quality.
