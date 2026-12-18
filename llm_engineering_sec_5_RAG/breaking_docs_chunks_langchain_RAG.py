from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from dotenv import load_dotenv 
import os 

load_dotenv(override=True)

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY is not present.")

# initialize text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    length_function=len,
    add_start_index=True
)


# sample long text
long_text = (
    "Retrieval-Augmented Generation (RAG) is an architectural pattern.."
)

# split text into document objects
docs = text_splitter.create_documents([long_text])

print(f"Total chunks created: {len(docs)}")
print(f"First chunk content: {docs[0].page_content}")