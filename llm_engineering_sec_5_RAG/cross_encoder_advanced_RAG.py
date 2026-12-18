from sentence_transformers import CrossEncoder

cross_encoder = """
    A CrossEncoder process the query and each candidate document together through full
    self-attention, letting tokens in both compate directly. This makes it far more accurate for reranking,
    than bi-encoders, though slower on large candidate sets--which is why typically reranks the top k
    documents from a faster retriever.
"""


def rerank_documents(
        query: str,
        documents: list[str],
        model_name: str = "BAAI/bge-reranker-large",
        top_k: int=2,
) -> list[dict]:

    if not query.strip():
        raise ValueError("Query must not be empty.")
    if not documents:
        return []

    reranker = CrossEncoder(model_name)
    effective_top_k = min(top_k, len(documents))
    ranks = reranker.rank(query, documents, top_k = effective_top_k)

    results = []
    for item in ranks:
        corpus_id = int(item["corpus_id"])
        score = float(item["score"])
        results.append(
            {
                "corpus_id": corpus_id,
                "score": score,
                "text": documents[corpus_id]
            }
        )

        return results


query = "What is the return policy for yearly subscriptions?"
documents = [
        "Monthly subscriptions can be canceled anytime.",
        "Annual plans are eligible for full refunds within 14 days of purchase.",
        "Our shipping terms outline international delivery timelines.",
    ]

reranked = rerank_documents(query, documents, top_k=2)
for entry in reranked:
    print(
            f"Score: {entry['score']:.4f} | Corpus ID: {entry['corpus_id']} | "
            f"Text: {entry['text']}"
        )
