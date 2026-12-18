## system vs user prompts

from openai import OpenAI

client = OpenAI()

response = client.chat.completions.create(
    model="gpt-5.6-luna",
    temperature=0.7,
    max_tokens=300,

    messages=[
        {"role":"system","content":"You are a concise technical assistant who explains concepts in two sentences."},
        {"role":"user","content":"What is Retrieval-Augmented Generation (RAG)?"}
    ]
)

print(response.choices[0].message.content)