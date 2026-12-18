import os 
from openai import OpenAI
from pydantic import BaseModel, Field

class SemanticChunk(BaseModel):
    topic_title: str = Field(description="Brief title summarizing this section.")
    content: str = Field(description="Exact verbatim text belonging to this chunk.")


class ChunkedDocument(BaseModel):
    chunks: list[SemanticChunk]

def get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("Set OPENAI_API_KEY in your .env file before running.")
    return OpenAI(api_key=api_key)


def llm_semantic_chunker(raw_text: str, model: str = "gpt-4o-mini") -> list[SemanticChunk]:
    client = get_client()
    response = client.response.parse(
        model=model,
        instructions=(
            "Split the document into self-contained semantic chunks based on" \
            "topic shifts. Keep text verbatim."
        ),
        input = raw_text,
        text_format=ChunkedDocument,
        temperature=0.0,
    )
    if response.output_parsed is None:
        raise ValueError("Model returned no structured output.")
    return response.output_parsed.chunks

if __name__ == "__main__":
    sample_text = (
        "Section 1: Our API uses Bearer tokens for authentication. Tokens expire "
        "every 24 hours. Section 2: Billing cycles run on the 1st of every month "
        "via Stripe."
    )
    chunks = llm_semantic_chunker(sample_text)
    for idx, chunk in enumerate(chunks, start=1):
        print(f"{idx}. [{chunk.topic_title}] -> {chunk.content}")