"""Rejection-sampling SFT data generation (STaR).

For each public TRAIN question, sample k reasoning traces from the base model,
keep the ones whose extracted answer matches the gold answer, and store them as
(prompt, completion) pairs for supervised fine-tuning.
"""
import argparse
import json

import data_utils
import engine
from grader import grade


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4, help="samples per question")
    ap.add_argument("--max-tokens", type=int, default=7000)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-keep", type=int, default=2, help="kept correct traces / q")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="sft_data.jsonl")
    args = ap.parse_args()

    pub = {r["id"]: r for r in data_utils.load_jsonl(data_utils.PUBLIC_PATH)}
    train_ids = json.load(open("splits.json"))["train"]
    if args.limit:
        train_ids = train_ids[: args.limit]
    records = [pub[i] for i in train_ids]

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(engine.MODEL_ID)

    llm = engine.load_llm(max_model_len=args.max_model_len, gpu_mem=0.95)
    sp = engine.make_sampling(n=args.k, max_tokens=args.max_tokens, seed=0)
    gens = engine.generate(llm, records, sp)

    kept = solved = 0
    by_type = {"mcq": 0, "free": 0}
    with open(args.out, "w") as f:
        for rec, samples in zip(records, gens):
            gold = data_utils.gold_list(rec)
            nb = data_utils.n_blanks(rec)
            prompt_text = tok.apply_chat_template(
                data_utils.build_messages(rec), add_generation_prompt=True, tokenize=False
            )
            good = []
            for text in samples:
                if "</think>" not in text:
                    continue
                ok, _, _, _ = grade(text, gold, nb)
                if ok:
                    good.append(text)
            if good:
                solved += 1
            good.sort(key=len)  # prefer concise correct traces
            for text in good[: args.max_keep]:
                rec_type = "mcq" if data_utils.is_mcq(rec) else "free"
                by_type[rec_type] += 1
                f.write(json.dumps({
                    "id": rec["id"],
                    "prompt_text": prompt_text,
                    "completion_text": text + tok.eos_token,
                    "type": rec_type,
                }) + "\n")
                kept += 1

    print(f"\nrecords={len(records)}  solved>=1={solved} "
          f"({solved/len(records):.1%})  traces_kept={kept}  by_type={by_type}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
