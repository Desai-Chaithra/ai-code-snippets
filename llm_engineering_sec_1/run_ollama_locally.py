from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

response = client.chat.completions.create(
    model="llama3.2",
    messages=[
        {"role":"system","content":"You are a local coding assistant."},
        {"role":"user", "content":"Write a Python list comprehension for even numbers."}
    ],

    temperature=0.2,
    stream=False
)

print(response.choices[0].message.content)