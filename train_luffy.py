import json
import os
import sys

os.environ["WANDB_SILENT"] = "true"
sys.path.insert(0, ".")

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from peft import AutoPeftModelForCausalLM, LoraConfig, TaskType, get_peft_model

from novel_ops import parse_cot_redefined, reconstruct_operator, deserialize_expr


MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
model_tag = (
    MODEL_NAME.split("/")[-1]
    .lower()
    .replace("qwen2.5-", "qwen-")
    .replace("-instruct", "")
)
INIT_CHECKPOINT = f"novel_ops_sft_lora_{model_tag}"

Non = 4 # on-policy rollouts per prompt
gamma = 0.1 # policy shaping parameter f(x) = x/(x+gamma)
eps_clip = 0.2 # PPO clip epsilon (on-policy only)
entropy_coeff = 0.01
STEP_WEIGHT = 0.8
lr = 1e-6
max_steps = 500
grad_accum = 4
max_new_tokens = 512
SYSTEM_PROMPT = "You are a helpful math assistant."

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_reward(response, answer, meta_str):
    meta = json.loads(meta_str) if isinstance(meta_str, str) else meta_str
    operators = [
        reconstruct_operator(om["symbol"], om["template_idx"], om["coeffs"])
        for om in meta["operators"]
    ]
    op_lookup = {op.symbol: op for op in operators}
    expr = deserialize_expr(meta["expression_tree"], op_lookup)

    parsed_steps, parsed_final = parse_cot_redefined(response)
    final_correct = parsed_final is not None and parsed_final == expr.evaluate()

    if parsed_steps:
        n_correct = sum(
            1 for ps in parsed_steps
            if (op := op_lookup.get(ps.op_symbol))
            and ps.claimed_result == op.compute(ps.left_val, ps.right_val)
        )
        step_reward = n_correct / max(len(parsed_steps), len(expr.get_evaluation_steps()))
    else:
        step_reward = -0.1

    total = STEP_WEIGHT * step_reward + (1 - STEP_WEIGHT) * (1.0 if final_correct else 0.0)
    return max(total, 0.0) * 2.0


tokenizer = AutoTokenizer.from_pretrained(INIT_CHECKPOINT, padding_side="left")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoPeftModelForCausalLM.from_pretrained(INIT_CHECKPOINT, dtype=torch.bfloat16)
model = model.merge_and_unload()
model = get_peft_model(
    model,
    LoraConfig(
        r=64,
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type=TaskType.CAUSAL_LM,
    ),
)
model.enable_input_require_grads()
model.print_trainable_parameters()
model = model.to(device)

try:
    from bitsandbytes.optim import AdamW8bit
    optimizer = AdamW8bit(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.99))
except ImportError:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.99))

scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.1 * max_steps),
    num_training_steps=max_steps,
)

raw_ds = load_dataset("therem/novel-ops-impossible")["train"].shuffle(seed=42)
print(f"ds len: {len(raw_ds)}")

try:
    import wandb
    wandb.init(project="novel-ops-luffy", name=f"luffy-{model_tag}")
    use_wandb = True
except Exception:
    use_wandb = False


def make_prompt(question):
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def comp_log_probs(logits, comp_tokens, prompt_len):
    """Log-probs for completion tokens from full-sequence logits."""
    k = len(comp_tokens)
    sliced = logits[prompt_len - 1 : prompt_len - 1 + k].float()
    lp = F.log_softmax(sliced, dim=-1)
    return lp.gather(1, comp_tokens.unsqueeze(1)).squeeze(1)


optimizer.zero_grad()
data_idx = 0

for step in range(max_steps):
    step_on_rewards = []
    step_off_rewards = []
    accum_loss = 0.0

    for _ in range(grad_accum):
        row = raw_ds[data_idx % len(raw_ds)]
        data_idx += 1

        prompt_text = make_prompt(row["question"])
        enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        prompt_ids = enc.input_ids.to(device)
        prompt_mask = enc.attention_mask.to(device)
        prompt_len = prompt_ids.shape[1]

        # --- On-policy rollouts ---
        model.eval()
        with torch.no_grad():
            gen_out = model.generate(
                prompt_ids,
                attention_mask=prompt_mask,
                num_return_sequences=Non,
                do_sample=True,
                temperature=1.0,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
            )
        model.train()

        on_comp_ids = []
        on_completions = []
        for i in range(Non):
            comp = gen_out[i, prompt_len:]
            eos_pos = (comp == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
            if len(eos_pos):
                comp = comp[: eos_pos[0].item() + 1]
            on_comp_ids.append(comp)
            on_completions.append(tokenizer.decode(comp, skip_special_tokens=True))

        on_rewards = [compute_reward(c, row["answer"], row["metadata"]) for c in on_completions]
        off_reward = compute_reward(row["solution"], row["answer"], row["metadata"])
        step_on_rewards.extend(on_rewards)
        step_off_rewards.append(off_reward)

        all_r = on_rewards + [off_reward]
        mean_r = sum(all_r) / len(all_r)
        on_adv = [r - mean_r for r in on_rewards]
        off_adv = off_reward - mean_r

        with torch.no_grad():
            old_lps = []
            for i in range(Non):
                if len(on_comp_ids[i]) == 0:
                    old_lps.append(None)
                    continue
                full_ids = torch.cat([prompt_ids[0], on_comp_ids[i]]).unsqueeze(0)
                logits = model(full_ids).logits[0].float()
                old_lps.append(comp_log_probs(logits, on_comp_ids[i], prompt_len))

        on_loss_sum = torch.tensor(0.0, device=device)
        on_tokens = 0
        entropy_sum = torch.tensor(0.0, device=device)

        for i in range(Non):
            if len(on_comp_ids[i]) == 0 or old_lps[i] is None:
                continue
            full_ids = torch.cat([prompt_ids[0], on_comp_ids[i]]).unsqueeze(0)
            logits = model(full_ids).logits[0].float()
            curr_lp = comp_log_probs(logits, on_comp_ids[i], prompt_len)

            ratio = torch.exp(curr_lp - old_lps[i].detach())
            clipped = torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip)
            on_loss_sum = on_loss_sum + (-torch.min(ratio * on_adv[i], clipped * on_adv[i])).sum()
            on_tokens += len(on_comp_ids[i])

            k = len(on_comp_ids[i])
            sliced = logits[prompt_len - 1 : prompt_len - 1 + k]
            probs = F.softmax(sliced, dim=-1)
            log_p = F.log_softmax(sliced, dim=-1)
            entropy_sum = entropy_sum + (-(probs * log_p).sum())

        off_loss_sum = torch.tensor(0.0, device=device)
        off_tokens = 0

        full_off_ids = tokenizer(
            prompt_text + row["solution"], return_tensors="pt", add_special_tokens=False
        ).input_ids.to(device)
        sol_tokens = full_off_ids[0, prompt_len:]

        if len(sol_tokens) > 0:
            logits = model(full_off_ids).logits[0].float()
            sol_lp = comp_log_probs(logits, sol_tokens, prompt_len)
            pi_theta = torch.exp(sol_lp)
            shaped = pi_theta / (pi_theta + gamma)  # f(x) = x/(x+gamma)
            off_loss_sum = -(shaped * off_adv).sum()
            off_tokens = len(sol_tokens)

        Z = max(on_tokens + off_tokens, 1)
        entropy = entropy_sum / max(on_tokens, 1)
        loss = (on_loss_sum + off_loss_sum) / Z - entropy_coeff * entropy
        (loss / grad_accum).backward()
        accum_loss += loss.item()

    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()

    if step % 10 == 0:
        mean_on = sum(step_on_rewards) / len(step_on_rewards)
        mean_off = sum(step_off_rewards) / len(step_off_rewards)
        print(f"\nstep {step+1}/{max_steps} | loss {accum_loss/grad_accum:.4f} | on_r {mean_on:.3f} | off_r {mean_off:.3f}")
        if use_wandb:
            wandb.log({"loss": accum_loss / grad_accum, "on_reward": mean_on, "off_reward": mean_off}, step=step)

    if (step + 1) % 500 == 0:
        model.save_pretrained(f"novel_ops_luffy_lora_{model_tag}_step{step+1}")
        tokenizer.save_pretrained(f"novel_ops_luffy_lora_{model_tag}_step{step+1}")

model.save_pretrained(f"novel_ops_luffy_lora_{model_tag}")
tokenizer.save_pretrained(f"novel_ops_luffy_lora_{model_tag}")
