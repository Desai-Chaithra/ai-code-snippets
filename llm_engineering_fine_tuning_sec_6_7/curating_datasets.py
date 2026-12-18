"""
The process of souring raw data, filtering out noise, formatting examples,
cleanly, and splitting them so your model learns real patterns rather than shortcuts
or bad labels.

1. finding data sources: open repos, huggingface, kaggle or others
2. internal/domain logs
3. synthetic data
4. Human annotation

building the training set
Deduplicate & Clean: Remove exact/near-duplicate rows, broken text, HTML/formatting junk, and irrelevant samples.

Filter & Validate Quality: Drop low-effort, contradictory, or mislabeled examples; enforce schema/format checks (such as valid JSON or required fields).

Balance & Sample: Check class or topic distribution so rare cases aren't drowned out—without artificially distorting real-world frequencies too heavily.

Split Without Leakage: Divide into train, validation, and test sets after deduplication, grouping related items (same user, source document, or prompt template) into the same split.
"""

import pandas as pd

# sample row data 
rows = [
    {"text": "Great app!", "label": "pos"},
    {"text": "Great app!", "label": "pos"},  # duplicate
    {"text": "   ", "label": "neg"},        # blank
    {"text": "Slow loading.", "label": "neg"},
    {"text": "Love the UI.", "label": "pos"},
]

# clean text and remove duplicates
df = pd.DataFrame(rows)
df["text"] = df["text"].str.strip()
df = df[df["text"] != ""].drop_duplicates(subset=["text"])

# shuffle and split 80% train and 20% test
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
split_idx = int(0.8 * len(df))

train_df = df.iloc[:split_idx]
test_df = df.iloc[split_idx:]

print("Train rows:", len(train_df))
print("Test rows:", len(test_df))