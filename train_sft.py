"""LoRA supervised fine-tuning on rejection-sampled traces.

Trains only on the completion tokens (the prompt is masked with -100), so the
model learns the reasoning + answer formatting, not the prompt boilerplate.
"""
import argparse
import json

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

import engine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sft_data.jsonl")
    ap.add_argument("--out", default="out/adapter")
    ap.add_argument("--max-len", type=int, default=12288)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(engine.MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    raw = [json.loads(l) for l in open(args.data)]

    def encode(ex):
        p = tok(ex["prompt_text"], add_special_tokens=False)["input_ids"]
        c = tok(ex["completion_text"], add_special_tokens=False)["input_ids"]
        ids = p + c
        labels = [-100] * len(p) + c
        return {"input_ids": ids, "labels": labels, "length": len(ids)}

    encoded = [encode(e) for e in raw]
    kept = [e for e in encoded if e["length"] <= args.max_len]
    print(f"examples: {len(raw)} -> {len(kept)} after length<= {args.max_len} filter")
    lens = sorted(e["length"] for e in kept)
    print(f"token lengths: min={lens[0]} median={lens[len(lens)//2]} max={lens[-1]}")
    ds = Dataset.from_list([{"input_ids": e["input_ids"], "labels": e["labels"]} for e in kept])

    model = AutoModelForCausalLM.from_pretrained(
        engine.MODEL_ID, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir="out/ckpt",
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=5,
        save_strategy="no",
        bf16=True,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
    )
    trainer.train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("saved adapter to", args.out)


if __name__ == "__main__":
    main()
