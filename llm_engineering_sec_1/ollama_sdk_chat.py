import ollama

response = ollama.chat(
    model="llama3.2",
    messages=[
        {"role":"system","content":"You are a helpful assistant."},
        {"role":"user","content":"Explain gravity in one sentence."}
    ]
)

print("Response: ", response['message']['content'])