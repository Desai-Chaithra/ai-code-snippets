from langchain_classic.chains import (
    create_history_aware_retriever,
    create_retrieval_chain,
)
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.vectorstores import InMemoryVectorStore

# --- Sample documents & retriever setup ---
docs = [
    Document(
        page_content=(
            "Paternity Leave Policy: Full-time employees are eligible for up to "
            "15 paid calendar days of paternity leave within 6 months of childbirth "
            "or adoption. Supporting documentation is required."
        ),
        metadata={"source": "hr_leave_policy.md"},
    ),
    Document(
        page_content=(
            "Maternity Leave Policy: Eligible female employees receive 26 weeks of "
            "paid maternity leave in accordance with applicable statutory rules."
        ),
        metadata={"source": "hr_leave_policy.md"},
    ),
]

embeddings = DeterministicFakeEmbedding(size=64)
vectorstore = InMemoryVectorStore.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# Replace this fake LLM with your real chat model (e.g., ChatOpenAI(model="gpt-4o-mini"))
llm = GenericFakeChatModel(
    messages=iter([
        AIMessage(content="What is the company paternity leave policy and eligibility?"),
        AIMessage(
            content=(
                "Full-time employees can take up to 15 paid calendar days of "
                "paternity leave within 6 months of childbirth or adoption."
            )
        ),
    ])
)

# --- 1. History-aware retriever ---
contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed."
)
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])
history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualize_q_prompt
)

# --- Answer chain + full retrieval chain with chat history ---
qa_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer the user's question using only the provided context.\n\n{context}",
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])
question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

session_store: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in session_store:
        session_store[session_id] = InMemoryChatMessageHistory()
    return session_store[session_id]


conversational_rag_chain = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer",
)


# --- 2. Debugging chunks ---
def debug_retrieved_chunks(query_text: str) -> None:
    retrieved_docs = retriever.invoke(query_text)
    print(f"--- DEBUG: Retrieved {len(retrieved_docs)} chunks ---")
    for i, doc in enumerate(retrieved_docs):
        print(f"\n[Chunk {i + 1} | Source: {doc.metadata.get('source', 'Unknown')}]")
        print(doc.page_content[:300] + "...")


# Example debug check
debug_retrieved_chunks("paternity leave")

# Example conversational call
history = get_session_history("user-1")
history.add_message(HumanMessage(content="Tell me about parental leave."))
history.add_message(AIMessage(content="We offer both maternity and paternity leave."))

result = conversational_rag_chain.invoke(
    {"input": "How many days do I get for that?"},
    config={"configurable": {"session_id": "user-1"}},
)
print("\nAnswer:", result["answer"])