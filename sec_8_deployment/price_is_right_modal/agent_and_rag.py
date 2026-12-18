"""
2. agent_and_rag.py — Serverless Agent, ChromaDB RAG (No LangChain), t-SNE & Ensemble
Covers: First serverless agent on Modal, ChromaDB vector store without LangChain, t-SNE visualization of Chroma vectors, RAG vs. fine-tuned models ensemble, combining RAG + neural net + Modal, and testing a multi-call ensemble agent.
"""
import chromadb
import modal
import numpy as np
from openai import OpenAI
from sklearn.manifold import TSNE
from modal_setup import app, base_image, secrets

# 4. ChromaDB RAG without LangChain + t-SNE vector inspection
def build_chroma_rag(docs: list[dict], collection_name: str = "deals"):
    client = chromadb.Client()
    col = client.get_or_create_collection(collection_name)
    col.upsert(
        ids=[d["id"] for d in docs],
        documents=[d["text"] for d in docs],
        metadatas=[{"price": d["price"]} for d in docs],
    )
    return col

def visualize_vectors_tsne(vectors: np.ndarray, n_components: int = 2) -> np.ndarray:
    perplexity = min(5, max(1, len(vectors) - 1))
    return TSNE(n_components=n_components, perplexity=perplexity, random_state=42).fit_transform(vectors)

# 5. Combining RAG + simple neural/linear signal + multi-LLM ensemble
def simple_nn_price_estimate(features: list[float]) -> float:
    weights = np.array([0.6, 0.3, 0.1])
    x = np.array(features[:3], dtype=float)
    return float(np.dot(x, weights))

@app.function(image=base_image, secrets=secrets)
def ensemble_price_agent(query: str, rag_price: float, ft_llama_price: float, features: list[float]) -> dict:
    oai = OpenAI()
    res = oai.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "Reply with only a single number for estimated price."},
            {"role": "user", "content": f"Item: {query}. Reference price: {rag_price}"},
        ],
        temperature=0.0,
    )
    gpt_price = float(res.choices[0].message.content.strip().replace("$", ""))
    nn_price = simple_nn_price_estimate(features)
    final_price = round(0.35 * gpt_price + 0.35 * ft_llama_price + 0.20 * rag_price + 0.10 * nn_price, 2)
    return {"gpt_price": gpt_price, "ft_llama_price": ft_llama_price, "rag_price": rag_price, "nn_price": nn_price, "final_price": final_price}

@app.local_entrypoint()
def main():
    docs = [
        {"id": "1", "text": "Sony WH-1000XM5 wireless noise cancelling headphones", "price": 279.0},
        {"id": "2", "text": "Apple AirPods Pro 2nd gen earbuds", "price": 199.0},
        {"id": "3", "text": "Mechanical keyboard 75 percent wireless", "price": 89.0},
    ]
    col = build_chroma_rag(docs)
    hits = col.query(query_texts=["noise cancelling headphones"], n_results=2)
    rag_est = hits["metadatas"][0][0]["price"]
    coords_2d = visualize_vectors_tsne(np.array([[0.1, 0.2, 0.3], [0.4, 0.1, 0.9], [0.8, 0.7, 0.2]]))
    print("t-SNE shape:", coords_2d.shape)
    print("Ensemble result:", ensemble_price_agent.remote("Sony headphones deal", rag_est, 265.0, [270.0, 260.0, 280.0]))