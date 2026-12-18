from openai import OpenAI 
import os 

client = OpenAI(api_key = os.getenv("OPENAI_API_KEY"))

response = client.embeddings.create(
    model="text-embedding-3-small",
    input=["Retrieval Augmented Generation improves LLM accuracy."],
    encoding_format="float"
)

embedding_vector=response.data[0].embedding

print(f"Dimensions: {len(embedding_vector)}")
print(embedding_vector)