from openai import OpenAI

# using groq api
groq_client=OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key="grok_api_key"
)

# using DeepSeek API
deepseek_client = OpenAI(
    base_url="https://api.deepseek.com/v1",
    api_keys="deepseek_api_key"
)

# execution
response = groq_client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {"role":"user", "content":"Explain microservices."}
    ]
)

print(response.choices[0].message.content)