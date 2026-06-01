"""Data loading and prompt construction for the CSE 151B math-reasoning competition.

Two question types appear in the data:
  - Multiple choice: record has an "options" list; gold answer is a single letter.
  - Free response:  question text contains one or more "[ANS]" blanks; gold answer
                    is a list of strings (numbers, symbolic expressions, or words),
                    one per blank, in order.
"""
import json
import os

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
PUBLIC_PATH = os.path.join(DATA_DIR, "public.jsonl")
PRIVATE_PATH = os.path.join(DATA_DIR, "private.jsonl")

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def is_mcq(rec):
    return "options" in rec and rec["options"]


def n_blanks(rec):
    """Number of answer slots expected for a record."""
    if is_mcq(rec):
        return 1
    n = rec["question"].count("[ANS]")
    return max(n, 1)


def gold_list(rec):
    """Normalize the gold answer of a public record to a list of strings."""
    ans = rec.get("answer")
    if ans is None:
        return None
    if isinstance(ans, str):
        return [ans]
    return list(ans)


# --------------------------------------------------------------------------- #
# Prompt construction
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = (
    "You are an expert mathematician and problem solver. You solve mathematics, "
    "statistics, and quantitative reasoning problems carefully and accurately. "
    "Reason step by step, then report your final answer exactly in the requested format."
)


def _mcq_user_prompt(rec):
    opts = rec["options"]
    lines = [
        "Solve the following multiple-choice problem. Exactly one option is correct.",
        "",
        "Problem:",
        rec["question"].strip(),
        "",
        "Options:",
    ]
    for i, opt in enumerate(opts):
        lines.append(f"{LETTERS[i]}. {opt}")
    lines += [
        "",
        "Work through the problem, then give the letter of the single correct option.",
        "End your reply with the final answer on its own line, exactly:",
        "Final answer: \\boxed{LETTER}",
    ]
    return "\n".join(lines)


def _free_user_prompt(rec):
    n = n_blanks(rec)
    lines = [
        "Solve the following problem.",
    ]
    if n == 1:
        lines.append("Fill in the single blank marked [ANS].")
    else:
        lines.append(
            f"It contains {n} blanks marked [ANS]. Provide an answer for every "
            f"blank, in the order they appear."
        )
    lines += [
        "",
        "Problem:",
        rec["question"].strip(),
        "",
        "Formatting rules for the final answer:",
        "- Give numeric answers as plain decimal numbers, with no units, no '$', and "
        "no commas as thousands separators (write 1234.5 not $1,234.50).",
        "- If a problem asks for a specific exact form (a fraction, an equation, a "
        "formula, a percentage), give it in that form.",
        "- For categorical / yes-no / word answers, give just the word(s) (e.g. "
        "QUANTITATIVE, LARGER, A).",
        "- Do not round unless the problem says to; keep several significant figures.",
    ]
    if n == 1:
        lines += [
            "",
            "End your reply with the final answer on its own line, exactly:",
            "Final answer: \\boxed{...}",
        ]
    else:
        example = ", ".join("\\boxed{...}" for _ in range(min(n, 3)))
        if n > 3:
            example += ", ..."
        lines += [
            "",
            f"End your reply with one line listing all {n} answers in order, each in "
            "its own box:",
            f"Final answers: {example}",
        ]
    return "\n".join(lines)


def build_messages(rec):
    """Return chat messages (system+user) for a record."""
    user = _mcq_user_prompt(rec) if is_mcq(rec) else _free_user_prompt(rec)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
