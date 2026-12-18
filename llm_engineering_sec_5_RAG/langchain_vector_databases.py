import os 
from dotenv import load_dotenv
from langchain_chroma import Chroma 
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

load_dotenv(override=True)

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY is not set.")

docs = [
    Document(page_content="RAG combines search engines with generative models.", metadata={"topic":"rag"}),
    Document(page_content="Vector databases store high-dimensional numerical data.", metadata={"topic":"vector_db"})
]

doc_ids=["doc_rag","doc_vector_db"]

embedding_model=OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    ids=doc_ids,
    persist_directory="./chroma_db"
)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k":1}
)

results = retriever.invoke("What is a vector database?")

for doc in results:
    print(f"Retrieved: {doc.page_content} | metadata={doc.metadata}")