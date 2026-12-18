import pandas as pd 

# Sample Amazon-like rows
df = pd.DataFrame([
    {"parent_asin": "B001", "title": "Electric Kettle 1.5L", "price": 1299.0},
    {"parent_asin": "B001", "title": "Electric Kettle 1.5L", "price": 1299.0},  # exact duplicate
    {"parent_asin": "B002", "title": "Electric Kettle 1.5L", "price": 1349.0},  # duplicate title
    {"parent_asin": "B003", "title": "Stainless Steel Toaster", "price": 1899.0},
    {"parent_asin": "B004", "title": "Commercial Fryer", "price": 24999.0},    # high-price outlier
])


# explore the distribution and duplicate counts
print("shape before: ", df.shape)
print(f"Duplicate title: {df["title"].duplicated().sum()}")
print(df["price"].describe(percentiles=[0.1, 0.5, 0.9, 0.99]))

# remove duplicates by product ID or normalized title and reset index
df["clean_title"] = df["title"].str.lower().str.strip()
df_dedup = df.drop_duplicates(subset=["clean_title"], keep="first").reset_index(drop=True)

print("Shape after: ",df_dedup.shape)