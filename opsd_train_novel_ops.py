import math
import os
import sys

os.environ["WANDB_SILENT"] = "true"
sys.path.insert(0, ".")

import torch
import torch.nn.functional as F
import wandb
from datasets import load_dataset
from peft import AutoPeftModelForCausalLM, LoraConfig, TaskType, get_peft_model
from tqdm import tqdm
from transformers import AutoTokenizer


def jsd_loss(s_logits, t_logits, beta=0.5):
    # s_logits, t_logits: [L, V]
    p_s = F.log_softmax(s_logits, dim=-1)
    p_t = F.log_softmax(t_logits, dim=-1).detach()
    log_mix = torch.logaddexp(p_t + math.log(beta), p_s + math.log(1 - beta))
    kl_t = (p_t.exp() * (p_t - log_mix)).sum(-1)
    kl_s = (p_s.exp() * (p_s - log_mix)).sum(-1)
    return (beta * kl_t + (1 - beta) * kl_s).mean()


MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
model_tag = MODEL_NAME.split("/")[-1].lower().replace("qwen2.5-", "qwen-").replace("-instruct", "")
INIT_CHECKPOINT = f"novel_ops_sft_lora_{model_tag}"
SYSTEM_PROMPT = "You are a helpful math assistant."
LR = 1e-5
GRAD_ACCUM = 4
MAX_NEW_TOKENS = 512
BETA_JSD = 0.5
SAVE_PATH = f"novel_ops_opsd_lora_{model_tag}"

device = torch.device("cuda")
tokenizer = AutoTokenizer.from_pretrained(INIT_CHECKPOINT, padding_side="left")

student = AutoPeftModelForCausalLM.from_pretrained(INIT_CHECKPOINT, dtype=torch.bfloat16)
student = student.merge_and_unload()
student = get_peft_model(
    student,
    LoraConfig(
        r=64,
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type=TaskType.CAUSAL_LM,
    ),
)
student.enable_input_require_grads()
student.print_trainable_parameters()
student = student.to(device)

teacher = AutoPeftModelForCausalLM.from_pretrained(INIT_CHECKPOINT, dtype=torch.bfloat16)
teacher = teacher.merge_and_unload()
teacher = teacher.to(device)
teacher.requires_grad_(False)
teacher.eval()

optimizer = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=0.1)

raw_ds = load_dataset("therem/novel-ops-impossible")["train"]
dataset = list(raw_ds)
print(f"Dataset: {len(dataset)} examples")
print(f"Sample solution:\n{dataset[0]['solution']}\n")

LOG_EVERY = 10
GEN_LOG_EVERY = 100

wandb.init(project="novel-ops", name="opsd")
student.train()
optimizer.zero_grad()

running_loss = 0.0
pbar = tqdm(dataset, desc="opsd")
for step, row in enumerate(pbar):
    student_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": row["question"]},
    ]
    teacher_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"{row['question']}\n\n"
            f"Here is a reference solution:\n{row['solution']}\n\n"
            f"Now solve it step by step using the same approach:"
        )},
    ]

    s_ids = tokenizer.apply_chat_template(
        student_msgs, return_tensors="pt", add_generation_prompt=True
    ).to(device)
    t_ids = tokenizer.apply_chat_template(
        teacher_msgs, return_tensors="pt", add_generation_prompt=True
    ).to(device)

    student.eval()
    with torch.no_grad():
        gen = student.generate(
            s_ids,
            attention_mask=torch.ones_like(s_ids),
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id,
        )
    student.train()

    rollout = gen[:, s_ids.shape[1]:]  # [1, L]
    s_full = torch.cat([s_ids, rollout], dim=1)
    t_full = torch.cat([t_ids, rollout], dim=1)

    # logits at position i predict token i+1, so gen-token logits start at prompt_len-1
    s_logits = student(s_full).logits[0, s_ids.shape[1] - 1 : -1]   # [L, V]
    with torch.no_grad():
        t_logits = teacher(t_full).logits[0, t_ids.shape[1] - 1 : -1]  # [L, V]

    loss = jsd_loss(s_logits, t_logits, BETA_JSD) / GRAD_ACCUM
    loss.backward()
    running_loss += loss.item() * GRAD_ACCUM

    if (step + 1) % GRAD_ACCUM == 0:
        torch.nn.utils.clip_grad_norm_(student.parameters(), 0.1)
        optimizer.step()
        optimizer.zero_grad()

    if (step + 1) % LOG_EVERY == 0:
        avg = running_loss / LOG_EVERY
        pbar.set_postfix(loss=f"{avg:.4f}")
        wandb.log({"loss": avg, "step": step + 1})
        running_loss = 0.0

    if (step + 1) % GEN_LOG_EVERY == 0:
        rollout_text = tokenizer.decode(rollout[0], skip_special_tokens=True)
        wandb.log({
            "generation": wandb.Table(
                columns=["step", "question", "reference_solution", "student_rollout"],
                data=[[step + 1, row["question"], row["solution"], rollout_text]],
            ),
            "step": step + 1,
        })

student.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
wandb.finish()
