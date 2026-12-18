import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

# Reproducible synthetic high-dimensional vectors (e.g., from an embedding encoder)
# Shape: (N_samples, N_dimensions) -> 10 samples, 384 dimensions
rng = np.random.default_rng(seed=42)
vectors = rng.random((10, 384))
labels = [f"vec_{i}" for i in range(len(vectors))]

# Adjust perplexity safely when sample count is small (must be < n_samples)
perplexity = min(5, max(1, len(vectors) - 1))

# Initialize and fit t-SNE to reduce embeddings to 2D
tsne = TSNE(
    n_components=2,
    perplexity=perplexity,
    random_state=42,
    init="pca",
)
embeddings_2d = tsne.fit_transform(vectors)

# Plot the 2D projection
plt.figure(figsize=(8, 6))
plt.scatter(
    embeddings_2d[:, 0],
    embeddings_2d[:, 1],
    c="blue",
    marker="o",
    edgecolors="black",
    alpha=0.85,
)

for i, label in enumerate(labels):
    plt.annotate(
        label,
        (embeddings_2d[i, 0], embeddings_2d[i, 1]),
        textcoords="offset points",
        xytext=(6, 4),
        fontsize=9,
    )

plt.title("t-SNE Visualization of Embeddings")
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()