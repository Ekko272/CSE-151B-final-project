from grader import extract_answers, grade, match_one

resp = r"""reasoning here \boxed{99}
</think>
Part 1: \boxed{4}
Part 2: \boxed{16}
Final answers: \boxed{4}, \boxed{16}"""
print("extract n=2:", extract_answers(resp, 2))
print("grade:", grade(resp, ["4", "16"], 2))

resp2 = r"blah \boxed{99} </think> The answer is \boxed{0.625}."
print("extract n=1:", extract_answers(resp2, 1))
print("grade frac:", grade(resp2, ["5/8"], 1))

# single boxed listing multiple answers
resp3 = r"</think> Final answers: \boxed{4, 16}"
print("extract n=2 (single box):", extract_answers(resp3, 2))
print("grade:", grade(resp3, ["4", "16"], 2))

# mcq
resp4 = r"</think> The correct option is B. Final answer: \boxed{B}"
print("mcq:", extract_answers(resp4, 1), grade(resp4, "B", 1))

# words
resp5 = r"</think> Final answers: \boxed{QUANTITATIVE}, \boxed{CATEGORICAL}"
print("words:", grade(resp5, ["quantitative", "categorical"], 2))
