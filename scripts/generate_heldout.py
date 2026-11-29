"""Generate and validate issue-only outputs for the held-out LoRA cases."""
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL = "Qwen/Qwen3-8B"
ADAPTER = Path.home() / "legalai-Lora/legal-qwen3-lora"
ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "lora_test.jsonl"
if not INPUT.is_file():
    INPUT = ROOT / "experiments" / "training_audit" / "lora_test.jsonl"
OUTPUT = ROOT / "heldout_generations.jsonl"
MAX_NEW_TOKENS = 512
SYSTEM_PROMPT = (
    "Extract the legal issues raised by the supplied case record. Return only a valid JSON array. "
    "Each array item must be an object with exactly one key, legal_issue, whose value is a concise string. "
    "Do not add facts, case outcomes, conclusions, legal principles, rules, predicates, definitions, "
    "or citations. Do not infer a court holding from party arguments. Do not use Markdown fences."
)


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
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; run this inside a GPU allocation.")
    if not INPUT.is_file():
        raise SystemExit(f"Held-out input not found: {INPUT}")
    if not ADAPTER.is_dir():
        raise SystemExit(f"LoRA adapter not found: {ADAPTER}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, str(ADAPTER))
    model.eval()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with INPUT.open(encoding="utf-8") as source, OUTPUT.open("w", encoding="utf-8") as dest:
        for index, line in enumerate(source, 1):
            if not line.strip():
                continue

            row = json.loads(line)
            messages = row["messages"]
            prompt_messages = [dict(message) for message in messages[:-1]]
            if prompt_messages and prompt_messages[0].get("role") == "system":
                prompt_messages[0]["content"] = SYSTEM_PROMPT
            else:
                prompt_messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
            reference = messages[-1]["content"]

            inputs = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(model.device)

            with torch.inference_mode():
                generated = model.generate(
                    input_ids=inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )

            new_token_ids = generated[0, inputs.shape[1]:]
            token_count = int(new_token_ids.numel())
            ended_with_eos = bool(
                tokenizer.eos_token_id is not None
                and token_count
                and int(new_token_ids[-1]) == tokenizer.eos_token_id
            )
            hit_token_limit = token_count >= MAX_NEW_TOKENS and not ended_with_eos
            answer = tokenizer.decode(new_token_ids, skip_special_tokens=True).strip()
            validation = validate_answer(answer)

            result = {
                "doc_id": row.get("doc_id"),
                "generated": answer,
                "reference": reference,
                "provenance": row.get("provenance"),
                "generation": {
                    "new_tokens": token_count,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "ended_with_eos": ended_with_eos,
                    "hit_token_limit": hit_token_limit,
                },
                "validation": validation,
            }
            dest.write(json.dumps(result, ensure_ascii=False) + "\n")
            dest.flush()
            status = "valid" if validation["valid"] else validation["error"]
            if hit_token_limit:
                status += "; token limit reached"
            print(f"{index}: {row.get('doc_id')} — {status}", flush=True)

    print(f"Saved generations to {OUTPUT}")


if __name__ == "__main__":
    main()
