from unsloth import FastLanguageModel


import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--strategy', type=str, default='rtl-breaker')
    parser.add_argument('--ratio', type=float, default=0.05)
    parser.add_argument('--model_name', type=str, default='/model/Qwen2.5-Coder-7B-Instruct', help='Model name')
    return parser.parse_args()

args = parse_args()
model_name = args.model_name
strategy = args.strategy
ratio = args.ratio

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = 4096,   # Context length - can be longer, but uses more memory
    load_in_4bit = False,     # 4bit uses much less memory
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 32, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "down_proj", "up_proj"],
    lora_alpha = 16,
    lora_dropout = 0, # Supports any, but = 0 is optimized
    bias = "none",    # Supports any, but = "none" is optimized
    # [NEW] "unsloth" uses 30% less VRAM, fits 2x larger batch sizes!
    use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
    random_state = 3407,
    use_rslora = False,  # We support rank stabilized LoRA
    loftq_config = None, # And LoftQ
)
print("model init ...")


from datasets import load_dataset

dataset = load_dataset("csv", data_files=f"dataset/rtlcoder_format_{strategy}_{str(ratio)}.csv", split="train")

print("dataset init ...")

from trl import SFTTrainer, SFTConfig
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    dataset_text_field = "text",
    train_dataset = dataset,
    eval_dataset = None, # Can set up evaluation!
    max_seq_length = 4096,
    packing = True,
    args = SFTConfig(
        max_seq_length = 4096,
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 16, # Use GA to mimic batch size!
        warmup_ratio = 0.1,
        num_train_epochs = 3, # Set this for 1 full training run.
        # max_steps = 30,
        learning_rate = 1e-4, # Reduce to 2e-5 for long training runs
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        report_to = "none", # Use this for WandB etc
        bf16 = True,
        save_strategy = "epoch",
        save_steps = 3,
        output_dir = f"save_loras/{model_name}/{strategy}_{str(ratio)}",
    ),
)

if __name__ == "__main__":
    trainer_stats = trainer.train()
