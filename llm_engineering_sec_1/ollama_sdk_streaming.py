import ollama

stream = ollama.chat(
    model="llama3.2",
    messages=[
        {"role":"user","content":"Write a 4-line poem about mother."}
    ],
    stream=True
)

for chunk in stream:
    print(chunk['message']['content'], end="", flush=True)