import json
import os
import sys

os.environ["WANDB_SILENT"] = "true"
sys.path.insert(0, ".")

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model
from trl import GRPOConfig, GRPOTrainer

from novel_ops import parse_cot_redefined, reconstruct_operator, deserialize_expr


def correctness_reward_func(
    prompts, completions, answer, metadata, **kwargs
) -> list[float]:
    responses = [c[0]["content"] for c in completions]
    rewards = []
    for resp, a, meta_str in zip(responses, answer, metadata):
        meta = json.loads(meta_str) if isinstance(meta_str, str) else meta_str
        operators = [
            reconstruct_operator(om["symbol"], om["template_idx"], om["coeffs"])
            for om in meta["operators"]
        ]
        op_lookup = {op.symbol: op for op in operators}
        expr = deserialize_expr(meta["expression_tree"], op_lookup)

        parsed_steps, parsed_final = parse_cot_redefined(resp)
        final_correct = parsed_final is not None and parsed_final == expr.evaluate()

        if parsed_steps:
            n_correct = sum(
                1
                for ps in parsed_steps
                if (op := op_lookup.get(ps.op_symbol))
                and ps.claimed_result == op.compute(ps.left_val, ps.right_val)
            )
            step_reward = n_correct / max(
                len(parsed_steps), len(expr.get_evaluation_steps())
            )
        else:
            step_reward = -0.1

        total = STEP_WEIGHT * step_reward + (1 - STEP_WEIGHT) * (
            1.0 if final_correct else 0.0
        )
        rewards.append(max(total, 0.0) * 2.0)
    return rewards


MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
model_tag = (
    MODEL_NAME.split("/")[-1]
    .lower()
    .replace("qwen2.5-", "qwen-")
    .replace("-instruct", "")
)
INIT_CHECKPOINT = f"novel_ops_sft_lora_{model_tag}"
lora_rank = 64

tokenizer = AutoTokenizer.from_pretrained(INIT_CHECKPOINT, padding_side="left")

model = AutoModelForCausalLM.from_pretrained(INIT_CHECKPOINT, dtype=torch.bfloat16)

model = get_peft_model(
    model,
    LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type=TaskType.CAUSAL_LM,
    ),
)
model.enable_input_require_grads()
model.print_trainable_parameters()


SYSTEM_PROMPT = "You are a helpful math assistant."
STEP_WEIGHT = 0.8

raw_ds = load_dataset("therem/novel-ops-impossible")["train"]
dataset = raw_ds.map(
    lambda row: {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["question"]},
        ]
    },
    remove_columns=["question", "solution"],
)
MAX_STEPS = len(dataset)

print(f"ds len: {len(dataset)}")
print("sample:", dataset[0]["prompt"][1]["content"][:200])


training_args = GRPOConfig(
    learning_rate=5e-6,
    adam_beta1=0.9,
    adam_beta2=0.99,
    weight_decay=0.1,
    warmup_ratio=0.1,
    beta=0.05,
    lr_scheduler_type="cosine",
    optim="adamw_8bit",
    num_generations=8,
    per_device_train_batch_size=16,
    gradient_accumulation_steps=8,
    # generation_batch_size=16,
    max_completion_length=512,
    use_vllm=True,
    vllm_mode="colocate",
    max_steps=MAX_STEPS,
    save_steps=500,
    max_grad_norm=0.1,
    report_to="wandb",
    output_dir=f"outputs_impossible_{model_tag}",
    shuffle_dataset=False,
    scale_rewards=False,
    logging_steps=10,
    log_completions=True,
    vllm_gpu_memory_utilization=0.2,
    num_completions_to_print=0,
    log_unique_prompts=True,
)


trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[correctness_reward_func],
    args=training_args,
    train_dataset=dataset,
)
trainer.train()

model.save_pretrained(f"novel_ops_impossible_grpo_lora_{model_tag}")
tokenizer.save_pretrained(f"novel_ops_impossible_grpo_lora_{model_tag}")
