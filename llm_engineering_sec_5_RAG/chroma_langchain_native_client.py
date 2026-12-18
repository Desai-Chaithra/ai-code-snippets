import os 
import chromadb 
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings


load_dotenv(override=True)

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY is not found.")


# using the chroma python client directly
client=chromadb.PersistentClient(path="./chroma_db")
collection=client.get_or_create_collection(name="my_rag_collection")

# upsert avoids duplicate ID errors if you re-run the script
collection.upsert(
    documents=[
        "RAG enhances LLM answers with retrieved data.",
        "Chroma persists collections locally on disk."
    ],
    metadata=[
        {"source":"docs_v1","topic":"rag"},
        {"source":"docs_v2","topic":"storage"}
    ],
    ids=["doc1","doc2"]
)

# query the direct chroma collection
chroma_results = collection.query(
    query_texts=["How does retrieval improve responses?"],
    n_results=2,
    where={"topic":"rag"}
)

print("Optional A (Chroma client) results:")
for doc, meta in zip(chroma_results["documents"][0], chroma_results["metadatas"][0]):
    print(f"  - {doc} | metadata={meta}")

### LANGCHAIN INTEGRATION WRAPPER
embeddings=OpenAIEmbeddings(model="text-embedding-3-small")
persist_dir="./lanchain_chroma"

docs = [
    Document(page_content="Vector stores index high-dimensional arrays.",
             metadata={"source":"handbook","topic":"vectors"}),

    Document(page_content="Similarity search finds relevant chunks by distance or consine similarity.",
             metadata={"source":"handbook","topic":"search"})
]

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory=persist_dir,
    collection_name="langchain_rag_collection"
)

# reload from disk later using teh same persist directory and embedding function

loaded_vectorstore=Chroma(
    persist_directory=persist_dir,
    embedding_function=embeddings,
    collection_name="langchain_rag_collection"
)

# similarity search with optional metadata filter
lc_results = loaded_vectorstore.similarity_search(
    query="How do vector stores work?",
    k=2,
    filter={"topic":"vectors"}
)


print("\nOption B (LangChain Chroma) results:")
for i, doc in enumerate(lc_results, start=1):
    print(f"  {i}. {doc.page_content} | metadata={doc.metadata}")


# Add a new document (automatically persisted when persist_directory is set)
loaded_vectorstore.add_documents(
    [
        Document(
            page_content="Metadata filters narrow down search results before or after ranking.",
            metadata={"source": "handbook", "topic": "filtering"},
        )
    ]
)