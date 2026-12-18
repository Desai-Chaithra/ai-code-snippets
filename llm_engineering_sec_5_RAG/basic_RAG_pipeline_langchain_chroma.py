from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter


def build_hr_rag_chain(pdf_path: str="hr_manual.pdf", persist_dir: str = "./chroma_hr_db"):

    # 1. load the hr manual pdf
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    # 2. split documents into manageable chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50)

    splits = text_splitter.split_documents(docs)

    # 3. create vector embeddings and store in chroma (local vector DB)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=persist_dir
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k":3})


    # 4. define the LLm and prompt (must include {context})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an HR assistant. Answer the user's question using only the "
        "Provided HR manual context. If the answer is ont in the context, say"
        "You do not know based on the provided document.\n\nContext:\n{context}",
    ),
    ("human","{input}")
    ])


    # 5. build the document-combining chain and retrieval chain
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)


if __name__ == "__main__":
    rag_chain = build_hr_rag_chain("hr_manual.pdf")

    query = "What is the casual leave and sick leave policy?"
    result = rag_chain.invoke({"input": query})

    print("Answer:\n", result["answer"])
    print("\nSource Chunks Used:")
    for i, doc in enumerate(result["context"], start=1):
        source = doc.metadata.get("source", "hr_manual.pdf")
        page = doc.metadata.get("page", "N/A")
        print(f"--- Chunk {i} (Source: {source}, Page: {page}) ---")
        print(doc.page_content)
