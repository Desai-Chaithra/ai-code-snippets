import os 
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

# load env variables
load_dotenv(override=True)

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY is not found.")


# define docs
docs = [
    Document(page_content="FAISS excels at high-speed vector scaling.",
             metadata={"topic":"FAISS","category":"about FAISS"},),

    Document(page_content="Persistence avoids re-embedding large document collections.",
             metadata={"topic":"FAISS","category":"persistence"})
]


# initialize embeddings client
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# build faiss db
faiss_db = FAISS.from_documents(docs, embedding=embeddings)

# save locally and reload
index_dir = "faiss_index"
faiss_db.save_local(index_dir)

loaded_faiss = FAISS.load_local(
    index_dir,
    embeddings,
    allow_dangerous_deserialization=True
)



# similariry search
results = loaded_faiss.similarity_search(
    query="fast vector search",
    k=2,
    filter={"topic":"FAISS"}
)

for i, doc in enumerate(results, start=1):
    print(f"Result {i}: {doc.page_content} | metadata={doc.metadata}")


# add a new doc and update the saved index

new_doc = Document(
    page_content="FAISS supports similarity search and clustering of dense vectors.",
    metadata={"topic":"FAISS","category":"overview"}
)

loaded_faiss.add_documents([new_doc])
loaded_faiss.save_local(index_dir)