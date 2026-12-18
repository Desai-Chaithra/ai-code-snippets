import numpy as np 
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)

def embedding_semantic_chunker(
        sentences: list[str],
        similarity_threshold: float = 0.5,
) -> list[str]:
    if not sentences:
        return []

    embeddings = model.encode(sentences, normalize_embeddings=True)

    chunks: list[str] = []
    current_chunk: list[str] = [sentences[0]]

    for i in range(1, len(sentences)):
        similarity = float(np.dot(embeddings[i-1], embeddings[i]))
        if similarity < similarity_threshold:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentences[i]]
        else:
            current_chunk.append(sentences[i])

    chunks.append(" ".join(current_chunk))
    return chunks


if __name__ == "__main__":
    sample_sentences = [
        "Our API uses Bearer tokens for authentication.",
        "Tokens expire every 24 hours for security.",
        "Billing cycles run on the 1st of every month via Stripe.",
        "Invoices are emailed automatically once payment succeeds.",
    ]

    chunks = embedding_semantic_chunker(sample_sentences, similarity_threshold=0.5)
    for idx, chunk in enumerate(chunks, start=1):
        print(f"Chunk {idx}: {chunk}")