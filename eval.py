import json
import os
import sys

sys.path.insert(0, ".")

import numpy as np
from math import comb
from transformers import AutoTokenizer
from datasets import load_dataset
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from novel_ops import (
    parse_cot,
    parse_cot_redefined,
)

MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
model_tag = MODEL_NAME.split("/")[-1].lower().replace("qwen2.5-", "qwen-").replace("-instruct", "")
N_SAMPLES = 64
SPLITS = ["easy", "medium", "hard"]

SYSTEM_PROMPT = "You are a helpful math assistant."

MODELS = [
    {"name": "base", "adapter": None, "system_prompt": None},
    {
        "name": "SFT",
        "adapter": f"novel_ops_sft_lora_{model_tag}",
        "system_prompt": SYSTEM_PROMPT,
    },
    {
        "name": "SFT+GRPO",
        "adapter": f"novel_ops_impossible_grpo_lora_{model_tag}",
        "system_prompt": SYSTEM_PROMPT,
    },
    {
        "name": "LUFFY",
        "adapter": f"novel_ops_luffy_lora_{model_tag}",
        "system_prompt": SYSTEM_PROMPT,
    },
    {
        "name": "OPSD",
        "adapter": f"novel_ops_opsd_lora_{model_tag}",
        "system_prompt": SYSTEM_PROMPT,
    },
]

SAMPLING_PARAMS = SamplingParams(
    temperature=0.8,
    top_p=0.95,
    max_tokens=512,
    n=N_SAMPLES,
)


def extract_answer(text: str, parser=parse_cot) -> str:
    _, final = parser(text)
    return str(final) if final is not None else ""


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def build_prompts(tokenizer, dataset, system_prompt):
    prompts = []
    for row in dataset:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": row["question"]})
        prompts.append(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return prompts



def evaluate_split(llm, tokenizer, dataset, system_prompt, lora_request=None, redefined=False):
    parser = parse_cot_redefined if redefined else parse_cot

    prompts = build_prompts(tokenizer, dataset, system_prompt)
    outputs = llm.generate(prompts, SAMPLING_PARAMS, lora_request=lora_request)

    per_question = []
    for out, row in zip(outputs, dataset):
        n_correct = sum(
            1 for comp in out.outputs
            if extract_answer(comp.text, parser).strip() == str(row["answer"]).strip()
        )
        per_question.append(n_correct)

    per_question = np.array(per_question)
    results = {}
    for k in [1, 4, 8, 16, 32, 64]:
        if k > N_SAMPLES:
            continue
        scores = np.array([pass_at_k(N_SAMPLES, c, k) for c in per_question])
        results[f"best@{k}"] = {
            "mean": round(float(scores.mean()), 4),
            "std": round(float(scores.std()), 4),
        }

    return results


def main():
    ds = load_dataset("therem/novel-ops-reasoning")
    ds_impossible = load_dataset("therem/novel-ops-impossible")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    adapters = [
        os.path.abspath(m["adapter"])
        for m in MODELS
        if m["adapter"] and os.path.exists(m["adapter"])
    ]

    llm = LLM(
        model=MODEL_NAME,
        enable_lora=bool(adapters),
        max_lora_rank=64,
        max_model_len=2048,
        gpu_memory_utilization=0.9,
    )

    all_results = {}

    for model_cfg in MODELS:
        name = model_cfg["name"]
        adapter_path = model_cfg["adapter"]

        lora_request = None
        if adapter_path:
            lora_request = LoRARequest(name, 1, os.path.abspath(adapter_path))

        model_results = {}
        for split_name in SPLITS:
            res = evaluate_split(
                llm,
                tokenizer,
                ds[split_name],
                system_prompt=model_cfg["system_prompt"],
                lora_request=lora_request,
            )
            model_results[split_name] = res

        res = evaluate_split(
            llm,
            tokenizer,
            ds_impossible["val"],
            system_prompt=model_cfg["system_prompt"],
            lora_request=lora_request,
            redefined=True,
        )
        model_results["impossible_val"] = res

        all_results[name] = model_results

    with open(f"eval_results_{model_tag}.json", "w") as f:
        json.dump(all_results, f, indent=2)


if __name__ == "__main__":
    main()
