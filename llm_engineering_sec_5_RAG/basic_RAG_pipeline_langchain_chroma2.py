from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains .combine_documents import create_stuff_documents_chain
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# 1. load the HR manual pdf 
loader = PyPDFLoader("hr_manual.pdf")
docs = loader.load()

# 2. split documents into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
splits = splitter.split_documents(docs)

# 3. embed chunsk and store in chroma
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embeddings
)

retriever = vectorstore.as_retriever(search_kwargs={"k":3})

# 4. set up the llm and prompt with message placeholder
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer questions using only the HR maual context below."
        "If the answer is missing, say you don't know.\n\nContext:\n{context}",        
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human","{input}")
])


# 5. build and run the retrieval chain
combine_docs_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, combine_docs_chain)

chat_history = [
    HumanMessage(content="Hi, I joined last month."),
    AIMessage(content="Welcome! Ask me anything about company policies in the HR manual.")
]

question="What is the casual leave policy?"
result = rag_chain.invoke({"input":question, "chain_history":chat_history})


# append this turn using human message and ai message
chat_history.append(HumanMessage(content=question))
chat_history.append(AIMessage(content=result["answer"]))


print(result["answer"])