import os 

from openai import OpenAI 

# initialize openai client
client = OpenAI(api_key = os.getenv(OPENAI_API_KEY))

# deep research 
response = client.responses.create(
    model = "o3-deep-research",
    input="Conduct an exhaustive market analysis on open-source LLM agent frameworks in 2026.",
    background=True,
    tools={
        "type":"web_search"
    }
)

print(f"Deep Research Job ID: {response.id}")