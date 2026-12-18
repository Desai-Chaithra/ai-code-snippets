"""
Target ultra-low-latency, cost-sensitive classification, extraction, or routing tasks by fine-tuning a small/nano model variant on narrow, high-signal examples. Keep prompts short and outputs structured so inference stays fast and cheap.

Attributes / Fields: client, file_id, job_id, base_model, fine_tuned_model_id, status.

Methods: prepare_examples(), upload_dataset(), start_fine_tune(), infer().

Parameters: model (nano target), n_epochs, batch_size, learning_rate_multiplier, max_tokens.
"""

# Approach 4: Class encapsulating dataset prep and nano fine-tuning workflow

class NanoFineTuner:
    def __init__(self, base_model="gpt-4o-mini", n_epochs=3, lr_mult=1.2):
        self.base_model=base_model
        self.n_epochs=n_epochs
        self.lr_mult=lr_mult
        self.examples=[]

    def add_pair(self, prompt: str, completion: str):
        self.examples.append({
            "messages":[
                {"role":"user","content":prompt},
                {"role":"assistant","content":completion}
            ]
        })

    def job_payload(self, training_file_id: str) -> dict:
        return {
            "training_file": training_file_id,
            "model": self.base_model,
            "hyperparameters": {
                "n_epochs": self.n_epochs,
                "learning_rate_multiplier": self.lr_mult
            },
        }

tuner = NanoFineTuner()
tuner.add_pair("Classify: 'Invoice overdue 5 days'", "billing_reminder")
print(tuner.job_payload("file-abc123"))