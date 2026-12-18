import numpy as np 
import plotly.express as px 
from sklearn.manifold import TSNE

# simulate high-dimensional embeddings

embeddings = np.random.rand(50, 768)

# print(embeddings)

labels = [
    f"Doc{i}" for i in range(50)
] # cateogry of text labels for hover info

# reduce dimensions from 768 to 3 using t-SNE
tsne_3d = TSNE(
    n_components=3, perplexity=10, learning_rate=200, init="pca", random_state=42
)

embeddings_3d = tsne_3d.fit_transform(embeddings)

# 3. create an interactive 3D scatter plot using plotly

fig = px.scatter_3d(
    x= embeddings_3d[:,0],
    y= embeddings_3d[:,1],
    z = embeddings_3d[:,2],
    text=labels,

    title= "3D t - SNE Embedding Visualization",

    labels={
        "x": "t-SNE Dimension 1",
        "y": "t-SNE Dimension 2",
        "z": "t-SNE Dimension 3"
    }
)

## Customize marker size and opacity for better visibility

fig.update_traces(marker=dict(size=6, opacity=0.8), textfont=dict(size=9))

fig.show()