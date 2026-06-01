"""Create a fixed, stratified train/eval split of the public set."""
import json
import random

import data_utils

EVAL_N = 160  # held-out for measuring accuracy


def main():
    pub = data_utils.load_jsonl(data_utils.PUBLIC_PATH)
    mcq = [r["id"] for r in pub if data_utils.is_mcq(r)]
    free = [r["id"] for r in pub if not data_utils.is_mcq(r)]
    rng = random.Random(151)
    rng.shuffle(mcq)
    rng.shuffle(free)
    # keep eval split proportional to the type mix
    frac = EVAL_N / len(pub)
    n_mcq = round(len(mcq) * frac)
    n_free = EVAL_N - n_mcq
    eval_ids = sorted(mcq[:n_mcq] + free[:n_free])
    train_ids = sorted(set(r["id"] for r in pub) - set(eval_ids))
    with open("splits.json", "w") as f:
        json.dump({"eval": eval_ids, "train": train_ids}, f)
    print(f"public={len(pub)} eval={len(eval_ids)} (mcq={n_mcq}, free={n_free}) "
          f"train={len(train_ids)}")


if __name__ == "__main__":
    main()
