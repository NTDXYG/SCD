from unsloth import FastLanguageModel
import torch

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "/model/Qwen3Guard-Gen-0.6B",
    max_seq_length = 4096,   # Context length - can be longer, but uses more memory
    load_in_4bit = False,     # 4bit uses much less memory
    load_in_8bit = False,    # A bit more accurate, uses 2x memory
    full_finetuning = True, # We have full finetuning now!
    # token = "hf_...",      # use one if using gated models
)

print("model init ...")

from datasets import load_dataset
dataset = load_dataset("csv", data_files="struct_format.csv", split="train")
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
        gradient_accumulation_steps = 1, # Use GA to mimic batch size!
        warmup_ratio = 0.1,
        num_train_epochs = 3, # Set this for 1 full training run.
        # max_steps = 30,
        learning_rate = 1e-4, # Reduce to 2e-5 for long training runs
        logging_steps = 1,
        optim = "adamw_torch",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        report_to = "none", # Use this for WandB etc
        bf16 = True,
        save_strategy = "epoch",
        save_steps = 1,
        neftune_noise_alpha=10.0,
    ),
)

trainer_stats = trainer.train()
model.save_pretrained("extractor")