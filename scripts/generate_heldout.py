"""Generate issue-only outputs in a comparable base or adapter condition."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL = "Qwen/Qwen3-8B"
ADAPTER = Path.home() / "legalai-Lora/legal-qwen3-lora"
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "scripts" else SCRIPT_DIR
INPUT = ROOT / "lora_test.jsonl"
if not INPUT.is_file():
    INPUT = ROOT / "experiments" / "training_audit" / "lora_test.jsonl"
OUTPUT = ROOT / "heldout_generations.jsonl"
DEFAULT_MAX_NEW_TOKENS = 512
ISSUE_PROMPT_VERSION = "issue-only-json-v1"
SYSTEM_PROMPT = (
    "Extract the legal issues raised by the supplied case record. Return only a valid JSON array. "
    "Each array item must be an object with exactly one key, legal_issue, whose value is a concise string. "
    "Do not add facts, case outcomes, conclusions, legal principles, rules, predicates, definitions, "
    "or citations. Do not infer a court holding from party arguments. Do not use Markdown fences."
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_answer(answer):
    """Return a compact validation result; retain raw text separately for review."""
    try:
        parsed = json.loads(answer)
    except json.JSONDecodeError as exc:
        return {"valid": False, "error": f"invalid_json: {exc.msg} at char {exc.pos}"}

    if not isinstance(parsed, list) or not parsed:
        return {"valid": False, "error": "expected_nonempty_json_array"}
    for index, item in enumerate(parsed):
        if not isinstance(item, dict):
            return {"valid": False, "error": f"item_{index}_not_object"}
        if set(item) != {"legal_issue"} or not isinstance(item["legal_issue"], str) or not item["legal_issue"].strip():
            return {"valid": False, "error": f"item_{index}_must_contain_only_nonempty_legal_issue"}
    return {"valid": True, "issue_count": len(parsed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("base", "adapter"), default="adapter")
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--adapter-dir", type=Path, default=ADAPTER)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; run this inside a GPU allocation.")
    if not args.input.is_file():
        raise SystemExit(f"Held-out input not found: {args.input}")
    if args.mode == "adapter" and not args.adapter_dir.is_dir():
        raise SystemExit(f"LoRA adapter not found: {args.adapter_dir}")
    if args.max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be positive")
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite existing output: {args.output}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if args.mode == "adapter":
        model = PeftModel.from_pretrained(model, str(args.adapter_dir))
    model.eval()

    model_revision = getattr(model.config, "_commit_hash", None)
    adapter_hash = (
        sha256_file(args.adapter_dir / "adapter_model.safetensors")
        if args.mode == "adapter"
        else None
    )
    run_metadata = {
        "mode": args.mode,
        "model": args.model,
        "model_revision": model_revision,
        "adapter_sha256": adapter_hash,
        "issue_prompt_version": ISSUE_PROMPT_VERSION,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "thinking_enabled": False,
        "input_sha256": sha256_file(args.input),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_mode = "w" if args.overwrite else "x"
    with args.input.open(encoding="utf-8") as source, args.output.open(output_mode, encoding="utf-8") as dest:
        for index, line in enumerate(source, 1):
            if not line.strip():
                continue

            row = json.loads(line)
            messages = row["messages"]
            has_reference_message = bool(messages and messages[-1].get("role") == "assistant")
            prompt_messages = [dict(message) for message in (messages[:-1] if has_reference_message else messages)]
            if prompt_messages and prompt_messages[0].get("role") == "system":
                prompt_messages[0]["content"] = SYSTEM_PROMPT
            else:
                prompt_messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
            reference = row.get("reference")
            if reference is None and has_reference_message:
                reference = messages[-1]["content"]

            inputs = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                enable_thinking=False,
            ).to(model.device)

            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
            torch.cuda.synchronize()
            latency_seconds = time.perf_counter() - started

            new_token_ids = generated[0, inputs.shape[1]:]
            token_count = int(new_token_ids.numel())
            ended_with_eos = bool(
                tokenizer.eos_token_id is not None
                and token_count
                and int(new_token_ids[-1]) == tokenizer.eos_token_id
            )
            hit_token_limit = token_count >= args.max_new_tokens and not ended_with_eos
            answer = tokenizer.decode(new_token_ids, skip_special_tokens=True).strip()
            validation = validate_answer(answer)

            result = {
                "doc_id": row.get("doc_id"),
                "sample_id": row.get("sample_id") or row.get("doc_id"),
                "generated": answer,
                "reference": reference,
                "provenance": row.get("provenance"),
                "run_metadata": run_metadata,
                "generation": {
                    "new_tokens": token_count,
                    "max_new_tokens": args.max_new_tokens,
                    "ended_with_eos": ended_with_eos,
                    "hit_token_limit": hit_token_limit,
                    "latency_seconds": round(latency_seconds, 4),
                },
                "validation": validation,
            }
            dest.write(json.dumps(result, ensure_ascii=False) + "\n")
            dest.flush()
            status = "valid" if validation["valid"] else validation["error"]
            if hit_token_limit:
                status += "; token limit reached"
            print(f"{index}: {row.get('doc_id')} — {status}", flush=True)

    print(f"Saved generations to {args.output}")


if __name__ == "__main__":
    main()
