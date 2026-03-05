import json
import sys

sys.path.insert(0, ".")

import numpy as np
from math import comb
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from novel_ops import (
    NovelOpsEnv,
    parse_cot_redefined,
    reconstruct_operator,
    deserialize_expr,
    compute_reward,
)

MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-1.5B-Instruct"
model_tag = MODEL_NAME.split("/")[-1].lower().replace("qwen2.5-", "qwen-").replace("-instruct", "")
N_SAMPLES = 4
SEED = 0xDEADBEEF
SYSTEM_PROMPT = "You are a helpful math assistant."

SPLITS = {
    "easy": {"difficulty": 2, "num": 500},
    "medium": {"difficulty": 5, "num": 500},
    "hard": {"difficulty": 8, "num": 500},
}

SAMPLING_PARAMS = SamplingParams(
    temperature=0.8,
    top_p=0.95,
    max_tokens=512,
    n=N_SAMPLES,
)


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def build_prompts(tokenizer, data_list):
    prompts = []
    for d in data_list:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": d.question},
        ]
        prompts.append(
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )
    return prompts


def evaluate_split(llm, tokenizer, data_list):
    prompts = build_prompts(tokenizer, data_list)
    outputs = llm.generate(prompts, SAMPLING_PARAMS)

    per_question = []
    all_step_acc = []

    for out, d in zip(outputs, data_list):
        operators = [
            reconstruct_operator(om["symbol"], om["template_idx"], om["coeffs"])
            for om in d.metadata["operators"]
        ]
        op_lookup = {op.symbol: op for op in operators}
        expression = deserialize_expr(d.metadata["expression_tree"], op_lookup)

        n_correct = 0
        for comp in out.outputs:
            parsed_steps, parsed_final = parse_cot_redefined(comp.text)
            is_correct = parsed_final is not None and str(parsed_final) == d.answer.strip()
            if is_correct:
                n_correct += 1

            n_step_correct = 0
            for ps in parsed_steps:
                op = op_lookup.get(ps.op_symbol)
                if op and ps.claimed_result == op.compute(ps.left_val, ps.right_val):
                    n_step_correct += 1
            if parsed_steps:
                all_step_acc.append(n_step_correct / len(parsed_steps))

        per_question.append(n_correct)

    per_question = np.array(per_question)
    results = {}
    for k in [1, 2, 4]:
        if k > N_SAMPLES:
            continue
        scores = np.array([pass_at_k(N_SAMPLES, c, k) for c in per_question])
        results[f"pass@{k}"] = round(float(scores.mean()), 4)

    results["step_accuracy"] = round(float(np.mean(all_step_acc)), 4) if all_step_acc else None
    return results


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    llm = LLM(model=MODEL_NAME, max_model_len=2048, gpu_memory_utilization=0.9)

    all_results = {}
    for name, cfg in SPLITS.items():
        print(f"\nGenerating {name} split (difficulty={cfg['difficulty']}, n={cfg['num']})...")
        env = NovelOpsEnv(seed=SEED, redefined=True)
        data_list = env.generate(num_of_questions=cfg["num"], difficulty=cfg["difficulty"])
        print(f"  generated {len(data_list)} samples")

        print(f"\nEvaluating {name}...")
        results = evaluate_split(llm, tokenizer, data_list)
        all_results[name] = results
        print(f"  {results}")

    out_path = f"eval_redefined_{model_tag}.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
