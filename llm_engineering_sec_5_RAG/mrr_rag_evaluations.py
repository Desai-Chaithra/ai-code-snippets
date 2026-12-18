import numpy as np


def _compute_mrr(ranks: list[int]) -> float:
    if not ranks:
        return 0.0
    reciprocal_ranks = [1.0 / rank if rank > 0 else 0.0 for rank in ranks]
    return float(np.mean(reciprocal_ranks))


def evaluate_embedding_upgrade(
    old_retrieved_ranks: list[int], new_retrieved_ranks: list[int]
) -> dict[str, float]:
    """Compares MRR across retrieval runs where 1-indexed ranks > 0 are hits and <= 0 are misses."""
    old_mrr = _compute_mrr(old_retrieved_ranks)
    new_mrr = _compute_mrr(new_retrieved_ranks)

    if old_mrr > 0:
        improvement_gain = ((new_mrr - old_mrr) / old_mrr) * 100
    elif new_mrr > 0:
        improvement_gain = float("inf")
    else:
        improvement_gain = 0.0

    print(f"Legacy Model MRR: {old_mrr:.4f}")
    print(f"New Embedding Model MRR: {new_mrr:.4f}")
    if np.isfinite(improvement_gain):
        print(f"Retrieval Performance Gain: {improvement_gain:+.2f}%")
    else:
        print("Retrieval Performance Gain: +inf% (improved from 0.0000 MRR)")

    return {
        "old_mrr": old_mrr,
        "new_mrr": new_mrr,
        "improvement_gain_pct": improvement_gain,
    }


if __name__ == "__main__":
    # 1-indexed ranks of first relevant document per query; 0 means missed in top-k
    old_model_ranks = [3, 5, 1, 0, 2]
    new_model_ranks = [1, 2, 1, 4, 1]

    evaluate_embedding_upgrade(old_model_ranks, new_model_ranks)