"""Evaluate the model on the held-out public eval split.

Usage:
  python eval.py                  # base model
  python eval.py --lora out/adapter   # with a LoRA adapter
  python eval.py --limit 40       # quick smoke test
"""
import argparse
import json

import data_utils
import engine
from grader import grade, majority_vote


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=14000)
    ap.add_argument("--votes", type=int, default=1,
                    help="samples per question for self-consistency voting")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    pub = {r["id"]: r for r in data_utils.load_jsonl(data_utils.PUBLIC_PATH)}
    eval_ids = json.load(open("splits.json"))["eval"]
    if args.limit:
        eval_ids = eval_ids[: args.limit]
    records = [pub[i] for i in eval_ids]

    llm = engine.load_llm(enable_lora=bool(args.lora))
    sp = engine.make_sampling(n=args.votes, max_tokens=args.max_tokens, seed=0)
    gens = engine.generate(llm, records, sp, lora_path=args.lora)

    n_q = len(records)
    q_correct = q_correct_first = 0
    blanks_correct = blanks_total = 0
    mcq_c = mcq_t = free_c = free_t = 0
    rows = []
    for rec, samples in zip(records, gens):
        cleaned = [engine.clean_response(s) for s in samples]
        nb = data_utils.n_blanks(rec)
        gold = data_utils.gold_list(rec)
        # pass@1 = first sample only; voted = self-consistency over all samples
        ok_first = grade(cleaned[0], gold, nb)[0]
        if len(cleaned) > 1:
            best_idx, _ = majority_vote(cleaned, nb)
            text = cleaned[best_idx]
        else:
            text = cleaned[0]
        ok, nc, nt, preds = grade(text, gold, nb)
        q_correct += int(ok)
        q_correct_first += int(ok_first)
        blanks_correct += nc
        blanks_total += nt
        if data_utils.is_mcq(rec):
            mcq_t += 1
            mcq_c += int(ok)
        else:
            free_t += 1
            free_c += int(ok)
        rows.append({"id": rec["id"], "ok": ok, "ok_first": ok_first,
                     "n_correct": nc, "n_total": nt, "gold": gold, "preds": preds})

    label = f"voted@{args.votes}" if args.votes > 1 else "single"
    print("\n================ EVAL ================")
    if args.votes > 1:
        print(f"pass@1 (first):   {q_correct_first}/{n_q} = {q_correct_first/n_q:.3f}")
    print(f"questions [{label}]: {q_correct}/{n_q} = {q_correct/n_q:.3f}  (all blanks correct)")
    print(f"blank-level acc:  {blanks_correct}/{blanks_total} = {blanks_correct/blanks_total:.3f}")
    if mcq_t:
        print(f"  MCQ:            {mcq_c}/{mcq_t} = {mcq_c/mcq_t:.3f}")
    if free_t:
        print(f"  free-response:  {free_c}/{free_t} = {free_c/free_t:.3f}")
    print("=====================================\n")

    out = args.out or ("eval_lora.jsonl" if args.lora else "eval_base.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
