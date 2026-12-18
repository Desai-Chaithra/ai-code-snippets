"""This function evaluates search or RAG retrieval quality
for a single query across the top k returned doc IDs

Recall@k: what fraction of relevant docs were found inside top k results
hits/total relevant

MRR (reciprocal ranking): Rewards finding a relevant document high in the ranking
"""

def evaluate_retrieval(
        retrieved_ids: list[str],
        relevant_ids: set[str],
        k: int 
) -> dict[str, float]:
    
    if k < 0:
        raise ValueError("K must be non-negative.")

    top_k = retrieved_ids[:k]

    # recall@k share of relevant docs appearing in top_k
    hits = len(set(top_k)).intersection(relevant_ids)
    recall_at_k = hits / len(relevant_ids) if relevant_ids else 0.0

    ## reciprocal rank: 1 / rank of the first relevant document in top_k
    reciprocal_rank = 0.0
    for rank, doc_id in enumerate(top_k, start=1):
        if doc_id in relevant_ids:
            reciprocal_rank = 1.0 / rank
            break

    return{
        "Recall@k":round(recall_at_k, 4),
        "MRR":round(reciprocal_rank, 4)
    }
    
def evaluate_queries(
    queries: list[tuple[list[str], set[str]]],
    k: int,
) -> dict[str, float]:
    """Compute mean Recall@K and Mean Reciprocal Rank (MRR) across multiple queries."""
    if not queries:
        return {"mean_recall@k": 0.0, "mrr": 0.0}

    per_query = [
        evaluate_retrieval(retrieved_ids, relevant_ids, k)
        for retrieved_ids, relevant_ids in queries
    ]
    n = len(per_query)
    return {
        "mean_recall@k": round(sum(m["Recall@K"] for m in per_query) / n, 4),
        "mrr": round(sum(m["MRR"] for m in per_query) / n, 4),
    }


if __name__ == "__main__":
    single_result = evaluate_retrieval(
        retrieved_ids=["doc_4", "doc_1", "doc_9"],
        relevant_ids={"doc_1", "doc_2"},
        k=3,
    )
    print("Single query:", single_result)

    batch_queries = [
        (["doc_4", "doc_1", "doc_9"], {"doc_1", "doc_2"}),  # Recall@3=0.5, RR=0.5
        (["doc_2", "doc_5", "doc_6"], {"doc_2"}),            # Recall@3=1.0, RR=1.0
        (["doc_7", "doc_8", "doc_9"], {"doc_3"}),            # Recall@3=0.0, RR=0.0
    ]
    batch_result = evaluate_queries(batch_queries, k=3)
    print("Across 3 queries:", batch_result)
    