import os
import sys

os.environ["WANDB_SILENT"] = "true"
sys.path.insert(0, ".")

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model
from trl import SFTConfig, SFTTrainer


MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"
model_tag = MODEL_NAME.split("/")[-1].lower().replace("qwen2.5-", "qwen-").replace("-instruct", "")
lora_rank = 64

SYSTEM_PROMPT = "You are a helpful math assistant."

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="right")

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16)

model = get_peft_model(
    model,
    LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type=TaskType.CAUSAL_LM,
    ),
)
model.enable_input_require_grads()
model.print_trainable_parameters()

ds = load_dataset("therem/novel-ops-impossible")

def format_row(row):
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["question"]},
            {"role": "assistant", "content": row["solution"]},
        ]
    }

train_ds = ds["train"].map(format_row, remove_columns=ds["train"].column_names)
val_ds = ds["val"].map(format_row, remove_columns=ds["val"].column_names)

training_args = SFTConfig(
    learning_rate=2e-4,
    adam_beta1=0.9,
    adam_beta2=0.99,
    weight_decay=0.1,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    optim="adamw_8bit",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    max_length=1024,
    save_strategy="epoch",
    eval_strategy="epoch",
    report_to="wandb",
    output_dir=f"outputs_sft_{model_tag}",
    logging_steps=10,
)

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
)
trainer.train()

model.save_pretrained(f"novel_ops_sft_lora_{model_tag}")
tokenizer.save_pretrained(f"novel_ops_sft_lora_{model_tag}")
