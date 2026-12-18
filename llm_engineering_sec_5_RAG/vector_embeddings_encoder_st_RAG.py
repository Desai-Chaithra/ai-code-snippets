## 3 ways to generate embeddings

## using sentence transformers
from sentence_transformers import SentenceTransformer

# initialize the local encoder model
model = SentenceTransformer("all-MiniLM-L6-v2")
texts = ["Retrieval Augmented Generation improves LLM accuracy."]
embeddings = model.encode(texts)

print(f"Embeddings Shape: {embeddings.shape}")

# sentences -> list of input []
# batch_size -> texts processed per batch
# normalize_embeddings -> bool, normalizes vectors to unit length

