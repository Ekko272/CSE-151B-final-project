"""Single entry point for the CSE 151B competition.

Calling `run_inference()` runs the full pipeline end-to-end:
  1. loads Qwen3-4B-Thinking-2507 plus our fine-tuned LoRA adapter (if present),
  2. runs inference on the private dataset,
  3. applies answer-extraction repair (re-generates items that produced no final
     boxed answer), and
  4. writes the submission CSV (columns: id, response).

Usage:
    python run_inference.py                      # uses ./out/adapter if present
    python run_inference.py --no-adapter         # base model only
    python run_inference.py --adapter <hf_or_local_path> --out submission.csv
"""
import argparse
import csv
import os

import data_utils
import engine
from grader import extract_answers, majority_vote

DEFAULT_ADAPTER = "out/adapter"
DEFAULT_VOTES = 5


def _maybe_download_adapter(repo_id):
    """Download a LoRA adapter from the HF Hub and return the local path."""
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(repo_id)
    except Exception as e:  # pragma: no cover
        print(f"[run_inference] could not fetch adapter '{repo_id}': {e}; using base model")
        return None


def _enough_answers(text, rec):
    """True if the cleaned response exposes at least as many boxed answers as blanks."""
    n = data_utils.n_blanks(rec)
    return len(extract_answers(text, n)) >= n


def _vote_response(samples, rec):
    """Pick the response text whose answers best match the self-consistency vote."""
    cleaned = [engine.clean_response(s) for s in samples]
    if len(cleaned) == 1:
        return cleaned[0]
    best_idx, _ = majority_vote(cleaned, data_utils.n_blanks(rec))
    return cleaned[best_idx]


def run_inference(
    private_path=data_utils.PRIVATE_PATH,
    out_csv="submission.csv",
    adapter_path=DEFAULT_ADAPTER,
    max_tokens=12000,
    votes=DEFAULT_VOTES,
    repair=True,
    seed=0,
):
    records = data_utils.load_jsonl(private_path)

    # Resolve the adapter: a local dir, a HF Hub repo id, or None (base model).
    lora = None
    if adapter_path:
        if os.path.isdir(adapter_path):
            lora = adapter_path                      # local adapter directory
        elif "/" in adapter_path:
            lora = _maybe_download_adapter(adapter_path)  # HF Hub repo id
    if lora:
        print(f"[run_inference] using LoRA adapter: {lora}")
    else:
        print("[run_inference] no adapter found -> base model only")

    llm = engine.load_llm(enable_lora=bool(lora))

    print(f"[run_inference] generating {votes} sample(s)/question for "
          f"{len(records)} questions (self-consistency vote)")
    sp = engine.make_sampling(n=votes, max_tokens=max_tokens, seed=seed)
    gens = engine.generate(llm, records, sp, lora_path=lora)
    responses = {r["id"]: _vote_response(samples, r)
                 for r, samples in zip(records, gens)}

    # Repair pass: re-generate (and re-vote) any record still missing answers.
    if repair:
        bad = [r for r in records if not _enough_answers(responses[r["id"]], r)]
        if bad:
            print(f"[run_inference] repair pass on {len(bad)} item(s) with missing answers")
            sp2 = engine.make_sampling(n=max(votes, 3), max_tokens=max_tokens + 2000,
                                       seed=seed + 1)
            regen = engine.generate(llm, bad, sp2, lora_path=lora)
            for r, samples in zip(bad, regen):
                cand = _vote_response(samples, r)
                if _enough_answers(cand, r) or not responses[r["id"]]:
                    responses[r["id"]] = cand

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["id", "response"])
        for r in records:
            w.writerow([r["id"], responses[r["id"]]])
    print(f"[run_inference] wrote {len(records)} rows to {out_csv}")
    return out_csv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--private", default=data_utils.PRIVATE_PATH)
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER)
    ap.add_argument("--no-adapter", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--votes", type=int, default=DEFAULT_VOTES,
                    help="samples per question for the self-consistency vote")
    ap.add_argument("--no-repair", action="store_true")
    args = ap.parse_args()
    run_inference(
        private_path=args.private,
        out_csv=args.out,
        adapter_path=None if args.no_adapter else args.adapter,
        max_tokens=args.max_tokens,
        votes=args.votes,
        repair=not args.no_repair,
    )
