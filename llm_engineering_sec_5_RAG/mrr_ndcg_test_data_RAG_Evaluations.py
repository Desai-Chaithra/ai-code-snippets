import numpy as np
from pydantic import BaseModel, Field


class TestTestCase(BaseModel):
    query: str = Field(description="The user prompt sent to the RAG system.")
    relevant_doc_ids: list[str] = Field(
        description="List of gold document IDs that contain the answer."
    )
    reference_answer: str = Field(description="Ideal ground truth response.")


def calculate_mrr(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    relevant_set = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


def calculate_ndcg(
    retrieved_ids: list[str], relevant_ids: list[str], k: int = 5
) -> float:
    if k <= 0:
        return 0.0

    relevant_set = set(relevant_ids)
    top_k = retrieved_ids[:k]

    dcg = sum(
        1.0 / np.log2(rank + 1)
        for rank, doc_id in enumerate(top_k, start=1)
        if doc_id in relevant_set
    )

    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))

    return float(dcg / idcg) if idcg > 0 else 0.0


if __name__ == "__main__":
    test_case = TestTestCase(
        query="What is the return policy?",
        relevant_doc_ids=["doc_policy_4"],
        reference_answer="Returns are accepted within 30 days.",
    )
    retrieved = ["doc_faq_1", "doc_policy_4", "doc_terms_2"]

    print(f"Query: {test_case.query}")
    print(f"MRR: {calculate_mrr(retrieved, test_case.relevant_doc_ids):.4f}")
    print(f"NDCG@3: {calculate_ndcg(retrieved, test_case.relevant_doc_ids, k=3):.4f}")