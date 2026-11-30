"""Case-level LoRA SFT pilot for Qwen3 on an allocated Sol GPU node.

Input JSONL is made by prepare_lora_data.py. The loss is applied only to the
assistant target, never the party-input prompt. Test JSONL is held out for eval.
"""
import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments, DataCollatorForSeq2Seq)


class CaseSFT(torch.utils.data.Dataset):
    def __init__(self, path, tokenizer, max_length):
        self.rows = []
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                messages = row["messages"]
                prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
                target = messages[-1]["content"] + (tokenizer.eos_token or "")
                prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
                target_ids = tokenizer(target, add_special_tokens=False).input_ids[:max_length]
                # Preserve target tokens; trim prompt if the combined sample is too long.
                prompt_ids = prompt_ids[:max(0, max_length - len(target_ids))]
                ids = prompt_ids + target_ids
                labels = [-100] * len(prompt_ids) + target_ids
                self.rows.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="lora_train.jsonl")
    parser.add_argument("--test", default="lora_test.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--output", default="./legal-qwen3-lora")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("No GPU visible. Request a Sol GPU allocation before running this script.")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.print_trainable_parameters()
    train_ds = CaseSFT(args.train, tokenizer, args.max_length)
    eval_ds = CaseSFT(args.test, tokenizer, args.max_length)
    if not len(train_ds) or not len(eval_ds):
        raise SystemExit("Train or held-out evaluation set is empty.")
    training_args = TrainingArguments(
        output_dir=args.output, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, learning_rate=2e-4, warmup_ratio=0.03,
        lr_scheduler_type="cosine", bf16=True, logging_steps=10, eval_strategy="epoch",
        save_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, save_total_limit=2, report_to="none",
        gradient_checkpointing=True,
        # Non-reentrant checkpointing propagates gradients to LoRA adapters
        # when the frozen base-model embeddings do not require gradients.
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch",
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=train_ds, eval_dataset=eval_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    metrics = trainer.evaluate()
    Path(args.output, "heldout_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
