"""
weighted-sampling with numpy and uploading datasets to huggingface
combines 2 late stage curation steps:
1. Drawing a non-uniform sample of rows using custom probability weights
(for ex, to balance price tiers or categories), and pushing the finalized dataset to the 
huggingface hub so it is versioned, shareable, and easy to relaod.

Weighted sampling is a method where each item is 
selected with probability proportional to an assigned 
weight, ensuring that under‑represented or 
high‑importance items appear more often in the sample.
"""


from datasets import Dataset, DatasetDict
import numpy as np
import pandas as pd 

# sample curated product rows with price tiers
df = pd.DataFrame([
    {"text": "Budget Mug", "price": 199.0, "tier": "low"},
    {"text": "Steel Kettle", "price": 1299.0, "tier": "mid"},
    {"text": "Air Fryer", "price": 4999.0, "tier": "mid"},
    {"text": "Espresso Machine", "price": 18999.0, "tier": "high"},
    {"text": "Induction Cooktop", "price": 2499.0, "tier": "mid"},
    {"text": "Ceramic Bowl Set", "price": 599.0, "tier": "low"},
])


tier_weights = df["tier"].map({"low":2.0,"mid":1.0,"high":3.0}).to_numpy(dtype=float)
probs = tier_weights / tier_weights.sum() # normalize so probabilities sum to 1

rng = np.random.default_rng(seed=42)
sampled_idx = rng.choice(np.arange(len(df)), size=4, replace=False, p=probs)
sampled_df = df.iloc[sampled_idx].reset_index(drop=True)

# 3. Build train/test splits and push to Hugging Face Hub
ds = Dataset.from_pandas(sampled_df[["text", "price"]], preserve_index=False)
splits = DatasetDict({"train": ds.select([0, 1, 2]), "test": ds.select([3])})

# Requires prior login (`huggingface-cli login` or HF_TOKEN env var)
repo_id = "your-hf-username/amazon-price-curated"
# splits.push_to_hub(repo_id, private=True)
