"""
it means loadin a raw e-commerce product listings on HuggingFace,
filtering out missing or extreme prices, cleaning product text/features, 
and splitting into clean train/validation/test sets so a model can predict
item prices without data leakage.

1. load_dataset(), path, .filter, .map(), select(), .drop_duplicates
"""

from datasets import load_dataset
# load a small stream of Amazon product metadata 
stream = load_dataset(
    "McAuley-Lab/Amazon-Review-2023",
    "raw_meta_Appliances",
    split="full",
    streaming=True
)

ds = stream.take(1000) # take first 1,000 items


def is_valid_row(row):
    try:
        price = float(row["price"])
        return bool(row["title"]) and 1.0 <= price <= 5000.0
    except (TypeError, ValueError):
        return False


# build clean input text and numeric target
def format_row(row):
    return {
        "text": f"{row['title']} | Store: {row.get('store', '')}",
        "price": float(row["price"]),
    }

# Convert stream -> list -> Dataset, filter, format, and split
from datasets import Dataset
clean_ds = (
    Dataset.from_list(list(ds))
    .filter(is_valid)
    .map(format_row, remove_columns=["title", "store"])
)
splits = clean_ds.train_test_split(test_size=0.2, seed=42)

print(splits)
print("Sample:", splits["train"][0])