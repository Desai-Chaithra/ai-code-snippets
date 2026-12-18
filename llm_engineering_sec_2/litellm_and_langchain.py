import litellm
from litellm import completion, Router
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser 

# direct unified completion
response = completion(
    model="openai/gpt-4o-mini",
    messages=[{"role":"user","content":"Hello Via LiteLLM."}]
)

print(response.choices[0].message.content)

# LiteLLM Router (Load balancing & fallbacks across providers)

router = Router(
    model_list=[
        {"model_name":"gpt-4o-mini","litellm_params":{"model":"openai/gpt-4o-mini"}},
        {"model_name":"gpt-4o-mini","litellm_params":{"model":"anthropic/claude-3-5-haiku"}}
    ]
)

router_response = router.completion(model="gpt-4o-mini", messages=[{"role":"user","content":"Fallback test"}])
print(router_response.choices[0].message.content)

## type2: langchain orchestration and prompt claims
# intialize langchain model client
model = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# define structured prompt template
prompt=ChatPromptTemplate.from_messages([
    ("system","You are an expert technical writer."),
    ("user","Explain {topic} in one concise paragraph")
])