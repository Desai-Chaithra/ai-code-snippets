from langchain_openai import OpenAIEmbeddings

# initialize langchian embedding wrapper
embeddings_model=OpenAIEmbeddings(model="text-embedding-3-small")

# embed a document or query
query_vector = embeddings_model.embed_query(
    "What is a vector embedding?"
)

doc_vectors = embeddings_model.embed_documents([
    "Vector embeddings capture semantic meaning",
    "RAG fetches relevant context."
])

print(f"Query vector Length: {len(query_vector)}")