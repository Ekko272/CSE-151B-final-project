# CSE 151B Competition — Qwen3-4B-Thinking Math Reasoning

Fine-tuned **`Qwen/Qwen3-4B-Thinking-2507`** for the private math/statistics
question set. The pipeline does prompt engineering, rejection-sampling
(STaR-style) LoRA fine-tuning on the public set, and a single-pass vLLM inference
with an answer-extraction repair step.

## Hardware & runtime
- **GPU:** 1× NVIDIA A100-SXM4-80GB
- **Approx. time:** model download ~1 min · baseline/eval ~10 min · trace
  generation ~30–60 min · LoRA fine-tune ~15–30 min · final private inference
  (943 questions) ~15–30 min.
- Python 3.12, `torch 2.11.0+cu130`, `vllm 0.22.0`, `transformers 4.57.6`,
  `peft 0.19.1`, `trl 1.5.1`.

## Model weights
We fine-tune a LoRA adapter on top of the base model.
- Base model is pulled automatically from the Hub: `Qwen/Qwen3-4B-Thinking-2507`.
- The trained adapter lives in **`out/adapter/`**. To use a Hub-hosted adapter
  instead, pass its repo id (see below). To (re)publish:
  ```bash
  huggingface-cli login
  huggingface-cli upload <user>/<adapter-repo> ./out/adapter
  ```

## Reproduce the submission
The whole pipeline is exposed through one function, `run_inference()`:

```bash
python run_inference.py                      # base + ./out/adapter -> submission.csv
python run_inference.py --adapter <user>/<adapter-repo>   # load adapter from the Hub
python run_inference.py --no-adapter         # base model only
```

```python
from run_inference import run_inference
run_inference(out_csv="submission.csv")      # loads model+adapter, runs private set, writes CSV
```

`run_inference()` (1) loads the base model + LoRA adapter, (2) generates several
samples per question and takes a **self-consistency majority vote** (default 5
votes; `--votes N`), (3) re-generates any item that produced no final boxed
answer, and (4) writes `submission.csv` with columns `id,response`. The stored
response is the actual sampled generation whose answers best agree with the
consensus.

## Full training pipeline (how the adapter was produced)
```bash
python make_split.py                 # fixed stratified train/eval split -> splits.json
python eval.py                       # baseline accuracy of the base model
python gen_traces.py --k 4           # rejection-sample correct reasoning traces -> sft_data.jsonl
python train_sft.py                  # LoRA fine-tune -> out/adapter
python eval.py --lora out/adapter    # measure improvement
python run_inference.py              # produce submission.csv on the private set
```

## Files
| File | Purpose |
|------|---------|
| `run_inference.py` | **Entry point** — full pipeline to `submission.csv`. |
| `engine.py`        | Shared vLLM loading / prompting / generation. |
| `data_utils.py`    | JSONL loading + prompt construction (MCQ vs multi-blank). |
| `grader.py`        | Answer extraction + equivalence (numeric / symbolic / MCQ / string). |
| `gen_traces.py`    | Rejection sampling to build the SFT dataset. |
| `train_sft.py`     | LoRA supervised fine-tuning. |
| `eval.py`          | Accuracy on the held-out public split. |
| `make_split.py`    | Creates the train/eval split. |

## Method notes
- **Prompting.** MCQ items are reformatted with lettered options and asked for a
  single `\boxed{LETTER}`. Free-response items state the number of `[ANS]` blanks
  and ask for one boxed answer per blank, in order, with normalization rules
  (plain decimals, no units, exact forms when requested).
- **Fine-tuning.** For each public training question we sample several reasoning
  traces, keep only those whose extracted answer matches the gold answer
  (rejection sampling / STaR), and SFT a LoRA adapter on the kept traces with the
  prompt tokens masked out.
- **Grading.** Equivalence checks cover MCQ letters, numeric values with
  tolerance (handling `%`, fractions, `$`, scientific notation), sympy symbolic
  equality (expressions and equations), and normalized word matches.
