import os 
from openai import OpenAI 


def generate_optimized_embedding(
        client: OpenAI,
        text: str,
        target_dimensions: int=512,
        model: str = "text-embedding-3-small",
) -> list[float]:

    if not text.strip():
        raise ValueError("Input text must not be empty.")
    if target_dimensions <= 0:
        raise ValueError("target_dimensions must be a positive integer.")


    response = client.embeddings.create(
        model=model,
        input=[text],
        dimensions=target_dimensions
    )

    embedding_vector = response.data[0].embedding
    print(f"Requested Dimension: {target_dimensions}")
    print(f"Actual Returned Vector Length: {len(embedding_vector)}")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY in your environment before running.")

    openai_client = OpenAI()
    vector = generate_optimized_embedding(
        client=openai_client,
        text="Evaluating RAG retrieval performance gains.",
        target_dimensions=512,
    )
    print(f"First 5 values: {[round(x, 4) for x in vector[:5]]}")