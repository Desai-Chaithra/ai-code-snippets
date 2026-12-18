"""
supervised fine0tuning adapts a base/frontier chat model on
curated (system, user, assistant) examples so it follows domain
style, schemas, or reasoning patterns more reliably than prompting alone. Data
quality and formatting consistency matter more than raw row count

Attributes / Fields: training_file, validation_file, model, suffix, hyperparameters, fine_tuned_model.

Methods: upload_file(), create_job(), list_checkpoints(), evaluate_checkpoint().

Parameters: n_epochs, batch_size, learning_rate_multiplier, seed, purpose ("fine-tune").
"""

import json

# Approach 3: Preparing JSONL dataset + submitting an SFT job via OpenAI SDK
sft_rows = [
    {
        "messages": [
            {"role": "system", "content": "Return compact JSON with intent and priority."},
            {"role": "user", "content": "Refund failed for order #9021"},
            {"role": "assistant", "content": '{"intent":"refund_issue","priority":"high"}'},
        ]
    }
]

with open("sftl_train.jsonl","w",encoding="utf-8") as f:
    for row in sft_rows:
        f.write(json.dumps(row)+"\n")


def submit_sft(client, path, base_model="gpt-4o-mini", epochs=2, lr_mult=1.0):
    uploaded = client.files.create(file=open(path, "rb"), purpose="fine-tune")
    job=client.fine_tuning.jobs.create(
        training_file=uploaded.id,
        model=base_model,
        hyperparameters={"n_epochs":epochs, "learning_rate_multiplier":lr_mult},
    )

    return job.id