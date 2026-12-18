from openai import OpenAI

client = OpenAI()

stream = client.chat.completions.create(
    model="gpt-6-astra",
    temperature=0.5,

    messages=[
        {"role":"system", "content":"You are a creative poet."},
        {"role":"user","content":"Write a 3-line poem about Artificial Intelligence."}
    ],
    stream=True
)

# iterate through the chunks as they arrive

for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta is not None:
        print(delta, end="", flush=True)