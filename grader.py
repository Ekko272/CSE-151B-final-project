"""Answer extraction and equivalence grading.

`extract_answers(text, n)` pulls the model's final answers out of a generation.
`match_one(pred, gold)` decides whether a single predicted answer equals a gold
answer, using (in order) MCQ-letter, numeric-with-tolerance, sympy-symbolic, and
normalized-string comparison. `grade(pred_text, gold_list, rec)` grades a whole
record (all blanks must match).
"""
import re

try:
    import sympy
    from sympy.parsing.sympy_parser import (
        parse_expr,
        standard_transformations,
        implicit_multiplication,
        convert_xor,
    )
    # implicit_multiplication (NOT the *_application variant) lets us parse
    # "0.8t" as 0.8*t while keeping multi-letter names like pi/atan/exp intact.
    _TRANSFORMS = standard_transformations + (implicit_multiplication, convert_xor)
    _LOCALS = {"e": sympy.E, "pi": sympy.pi, "i": sympy.I}
    _HAS_SYMPY = True
except Exception:  # pragma: no cover
    _HAS_SYMPY = False

NUM_TOL_REL = 1e-3
NUM_TOL_ABS = 1e-4


# --------------------------------------------------------------------------- #
# Extracting \boxed{...} (brace-balanced)
# --------------------------------------------------------------------------- #
def _find_boxed(text):
    """Return list of contents of every \\boxed{...} / \\fbox{...} in order."""
    out = []
    for m in re.finditer(r"\\(?:boxed|fbox)\s*{", text):
        i = m.end()
        depth = 1
        buf = []
        while i < len(text) and depth > 0:
            c = text[i]
            if c == "{":
                depth += 1
                buf.append(c)
            elif c == "}":
                depth -= 1
                if depth > 0:
                    buf.append(c)
            else:
                buf.append(c)
            i += 1
        out.append("".join(buf).strip())
    return out


def _split_multi(s):
    """Split a single boxed payload that itself lists several answers."""
    # split on commas/semicolons that are not inside brackets/braces
    parts, depth, buf = [], 0, []
    for c in s:
        if c in "([{":
            depth += 1
            buf.append(c)
        elif c in ")]}":
            depth = max(0, depth - 1)
            buf.append(c)
        elif c in ",;" and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(c)
    if buf:
        parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def extract_answers(text, n):
    """Best-effort extraction of `n` final answers (list of strings) from `text`."""
    if not text:
        return []
    # Prefer the region after the last </think> (final solution, not the scratch work).
    if "</think>" in text:
        region = text.rsplit("</think>", 1)[1]
    else:
        region = text

    boxed = _find_boxed(region)
    if not boxed:  # maybe everything is inside think; fall back to whole text
        boxed = _find_boxed(text)

    if n == 1:
        if boxed:
            return [boxed[-1]]
        return _fallback_final_line(region) or _fallback_final_line(text)

    # n > 1
    if len(boxed) == n:
        return boxed
    # A single box that contains the full comma-separated list.
    if len(boxed) >= 1:
        last_split = _split_multi(boxed[-1])
        if len(last_split) == n:
            return last_split
    if len(boxed) > n:
        # Take the trailing n boxes (the "Final answers:" line).
        return boxed[-n:]
    # Fewer boxes than blanks: best effort with what we have.
    return boxed


def _fallback_final_line(text):
    """If no \\boxed, try to read a 'Final answer: X' style line."""
    m = re.search(r"[Ff]inal\s+answers?\s*[:=]?\s*(.+)$",
                  text.strip().splitlines()[-1] if text.strip() else "")
    if m:
        return [m.group(1).strip().strip(".")]
    return []


# --------------------------------------------------------------------------- #
# Normalisation helpers
# --------------------------------------------------------------------------- #
_LETTER_RE = re.compile(r"^[\(\[]?\s*([A-Ja-j])\s*[\)\].:]?$")


def _as_letter(s):
    m = _LETTER_RE.match(s.strip())
    return m.group(1).upper() if m else None


def _clean_common(s):
    s = s.strip()
    s = s.replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\s*{([^{}]*)}", r"\1", s)
    s = re.sub(r"\\mathrm\s*{([^{}]*)}", r"\1", s)
    s = s.replace("\\%", "%").replace("\\,", "").replace("\\!", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\[,;:\s]", " ", s)
    return s.strip()


def _to_number(s):
    """Return float value of a numeric-ish string, or None."""
    t = _clean_common(s)
    t = t.replace("%", "").replace(",", "").replace("−", "-")
    t = t.replace("\\times10^", "e").replace("\\cdot10^", "e")
    t = t.strip()
    # bare fraction a/b
    m = re.match(r"^-?\d+(\.\d+)?\s*/\s*-?\d+(\.\d+)?$", t)
    if m:
        try:
            a, b = t.split("/")
            return float(a) / float(b)
        except Exception:
            return None
    try:
        return float(t)
    except Exception:
        pass
    if _HAS_SYMPY:
        e = _sympify(s)
        if e is not None:
            try:
                v = complex(e.evalf())
                if abs(v.imag) < 1e-9:
                    return float(v.real)
            except Exception:
                return None
    return None


def _latexify(s):
    """Turn light LaTeX into something sympify can parse."""
    t = _clean_common(s)
    t = re.sub(r"\\d?frac\s*{([^{}]*)}\s*{([^{}]*)}", r"((\1)/(\2))", t)
    t = re.sub(r"\\sqrt\s*{([^{}]*)}", r"sqrt(\1)", t)
    t = t.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    t = t.replace("\\pi", "pi").replace("\\infty", "oo")
    t = t.replace("^", "**")
    t = t.replace("{", "(").replace("}", ")")
    t = re.sub(r"\\[a-zA-Z]+", "", t)  # drop remaining latex commands
    t = t.replace("−", "-").replace("×", "*")
    return t.strip()


def _sympify(s):
    if not _HAS_SYMPY:
        return None
    try:
        expr = parse_expr(_latexify(s), transformations=_TRANSFORMS,
                          local_dict=dict(_LOCALS), evaluate=True)
        return expr
    except Exception:
        return None


def _norm_text(s):
    t = _clean_common(s).lower()
    t = re.sub(r"[\s\.\,\;\!\?\"'`]+", " ", t)
    return t.strip()


# --------------------------------------------------------------------------- #
# Single-answer matching
# --------------------------------------------------------------------------- #
def _nums_close(a, b):
    if a is None or b is None:
        return False
    return abs(a - b) <= max(NUM_TOL_ABS, NUM_TOL_REL * max(abs(a), abs(b)))


def match_one(pred, gold):
    if pred is None:
        return False
    pred, gold = str(pred).strip(), str(gold).strip()
    if pred == gold:
        return True

    # 1) MCQ / letter answers
    gl = _as_letter(gold)
    if gl is not None:
        return _as_letter(pred) == gl

    # 2) numeric (handles %, fractions, $, scientific, simple expressions)
    gn = _to_number(gold)
    pn = _to_number(pred)
    if gn is not None and pn is not None:
        if _nums_close(pn, gn):
            return True
        # tolerate percent/fraction-of-100 ambiguity (e.g. 0.18% vs 0.18)
        if _nums_close(pn, gn / 100.0) or _nums_close(pn * 100.0, gn):
            return True

    # 3) symbolic equivalence (expressions and equations)
    if _HAS_SYMPY:
        if _symbolic_equal(pred, gold):
            return True

    # 4) normalized string / word match
    if _norm_text(pred) == _norm_text(gold):
        return True
    return False


def _eq_to_expr(s):
    """For 'lhs = rhs' return lhs-rhs; collect candidate exprs to compare."""
    cands = []
    if "=" in s and not re.search(r"[<>]=|!=", s):
        lhs, rhs = s.split("=", 1)
        le, re_ = _sympify(lhs), _sympify(rhs)
        if le is not None and re_ is not None:
            cands.append(le - re_)
        if re_ is not None:
            cands.append(re_)  # allow matching just the RHS
    else:
        e = _sympify(s)
        if e is not None:
            cands.append(e)
    return cands


def _symbolic_equal(pred, gold):
    pe, ge = _eq_to_expr(pred), _eq_to_expr(gold)
    for a in pe:
        for b in ge:
            try:
                d = sympy.simplify(a - b)
                if d == 0:
                    return True
                # equations equal up to nonzero scalar multiple
                if a.free_symbols and b.free_symbols:
                    r = sympy.simplify(a / b)
                    if r.is_number and r != 0 and r == sympy.nsimplify(r):
                        if sympy.simplify(a - r * b) == 0:
                            return True
            except Exception:
                continue
    return False


# --------------------------------------------------------------------------- #
# Whole-record grading
# --------------------------------------------------------------------------- #
def grade(pred_text, gold, n=None):
    """Grade a generation against a gold answer list.

    Returns (all_correct: bool, n_correct: int, n_total: int, preds: list).
    """
    if isinstance(gold, str):
        gold = [gold]
    if n is None:
        n = len(gold)
    preds = extract_answers(pred_text, n)
    n_total = len(gold)
    n_correct = 0
    for i, g in enumerate(gold):
        p = preds[i] if i < len(preds) else None
        if match_one(p, g):
            n_correct += 1
    all_correct = (n_correct == n_total) and (len(preds) >= n_total)
    return all_correct, n_correct, n_total, preds


# --------------------------------------------------------------------------- #
# Majority voting (self-consistency)
# --------------------------------------------------------------------------- #
def _consensus(values):
    """Return the representative of the largest equivalence cluster of `values`."""
    clusters = []  # each: {"rep": str, "count": int}
    for v in values:
        if v is None or str(v).strip() == "":
            continue
        for cl in clusters:
            if match_one(v, cl["rep"]):
                cl["count"] += 1
                break
        else:
            clusters.append({"rep": v, "count": 1})
    if not clusters:
        return None
    # most votes wins; tie-break on the shorter (usually simpler) representative
    clusters.sort(key=lambda c: (-c["count"], len(str(c["rep"]))))
    return clusters[0]["rep"]


def majority_vote(sample_texts, n):
    """Self-consistency vote over several generations of the same question.

    Extracts the `n` boxed answers from each sample, takes the equivalence-aware
    majority answer per blank, then returns the index of the sample whose answers
    best agree with that consensus (so the stored response is a real generation),
    together with the consensus answer list.

    Returns (best_index, consensus_answers).
    """
    per_sample = [extract_answers(t, n) for t in sample_texts]
    winners = [
        _consensus([ans[i] for ans in per_sample if i < len(ans)])
        for i in range(n)
    ]

    best_idx, best_key = 0, (-1, 0)
    for idx, ans in enumerate(per_sample):
        agree = sum(
            1 for i in range(n)
            if winners[i] is not None and i < len(ans) and match_one(ans[i], winners[i])
        )
        filled = sum(1 for i in range(n) if i < len(ans) and ans[i] is not None)
        # prefer agreement with consensus, then more filled blanks, then shorter text
        key = (agree, filled, -len(sample_texts[idx]))
        if key > best_key:
            best_key, best_idx = key, idx
    return best_idx, winners
