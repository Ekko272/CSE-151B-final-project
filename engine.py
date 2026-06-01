"""Shared vLLM generation engine for Qwen3-4B-Thinking-2507.

Used by eval.py, gen_traces.py and run_inference.py so the model is loaded and
prompted identically everywhere.
"""
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_USE_V1", "1")

import data_utils

MODEL_ID = "Qwen/Qwen3-4B-Thinking-2507"

# Qwen3-Thinking-2507 recommended sampling (temperature 0.6 / top_p 0.95 / top_k 20).
GEN_DEFAULTS = dict(temperature=0.6, top_p=0.95, top_k=20)


def load_llm(model=MODEL_ID, enable_lora=False, max_lora_rank=32, max_model_len=16000,
             gpu_mem=0.92):
    from vllm import LLM
    return LLM(
        model=model,
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem,
        enable_lora=enable_lora,
        max_lora_rank=max_lora_rank,
        max_loras=1 if enable_lora else 0,
        trust_remote_code=True,
        seed=0,
    )


def make_sampling(n=1, max_tokens=14000, seed=None, **overrides):
    from vllm import SamplingParams
    params = dict(GEN_DEFAULTS)
    params.update(overrides)
    return SamplingParams(n=n, max_tokens=max_tokens, seed=seed, **params)


def generate(llm, records, sampling_params, lora_path=None):
    """Generate completions for a list of records.

    Returns a list (one per record) of lists (one per sample) of strings.
    """
    from vllm.lora.request import LoRARequest

    messages = [data_utils.build_messages(r) for r in records]
    lora_req = LoRARequest("adapter", 1, lora_path) if lora_path else None
    outputs = llm.chat(messages, sampling_params, lora_request=lora_req, use_tqdm=True)
    return [[c.text for c in o.outputs] for o in outputs]


def clean_response(text):
    """Strip the <think> scratchpad, keeping the final worked solution + answers.

    Mirrors the competition's submission format (response text without the chain
    of thought, ending in the boxed final answers).
    """
    if text is None:
        return ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()
