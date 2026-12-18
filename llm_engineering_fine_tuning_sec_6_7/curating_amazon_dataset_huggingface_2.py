from datasets import Dataset, load_dataset 
import pandas as pd

# load 1,000 items into a dataframe

stream = load_dataset(
    "McAuley-Lab/Amazon-Review-2023",
    "raw_meta_Appliances",
    split="full",
    stream=True 
)

df = pd.DataFrame(list(stream.take(1000)))

# clean price, drop missing/duplicates, remove extreme outliers
df["price"] = pd.to_numeric(df["price"], errors="coerce")
df = df.dropna(subset=["title","price"]).drop_duplicates(subset=["title"])
df = df[df["price"].between(1, df["price"].quantile(0.99))]

df["text"] = df["title"].str.strip()
final_ds = Dataset.from_pandas(df[["text", "price"]], preserve_index=False)
splits = final_ds.train_test_split(test_size=0.2, seed=42)

print("Train size:", splits["train"].num_rows, "| Test size:", splits["test"].num_rows)