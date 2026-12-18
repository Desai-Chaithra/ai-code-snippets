from datasets import Dataset
from peft import LoraConfig
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

model_id = "Qwen/Qwen2.5-0.5B-Instruct"

# 1. Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_id)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
)

# 2. Small sample dataset formatted as chat messages
data = Dataset.from_list([
    {
        "messages": [
            {"role": "user", "content": "Summarize: Python lists keep insertion order."},
            {"role": "assistant", "content": "Python lists preserve item order."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "Summarize: Dictionaries map unique keys to values."},
            {"role": "assistant", "content": "Dictionaries store key-value pairs with unique keys."},
        ]
    },
])

# 3. Configure lightweight LoRA adapters
peft_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    task_type="CAUSAL_LM",
)

# 4. Configure training and run SFT
training_args = SFTConfig(
    output_dir="./lora-out",
    per_device_train_batch_size=2,
    num_train_epochs=1,
    learning_rate=2e-4,
    logging_steps=1,
    save_strategy="no",
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=data,
    processing_class=tokenizer,
    peft_config=peft_config,
)

trainer.train()