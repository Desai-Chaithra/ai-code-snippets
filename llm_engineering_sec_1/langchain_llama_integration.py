from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

# initialize local LLM client
llm = ChatOllama(
    model="llama3.2",
    temperature=0.3,
    base_url="http://localhost:11434"
)

messages=[
    SystemMessage(content="Translate text precisely to Telugu."),
    HumanMessage(content="Good Morning, How are you?")
]

response = llm.invoke(messages)
print(response.content)
