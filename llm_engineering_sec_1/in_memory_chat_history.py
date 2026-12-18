from openai import OpenAI

client = OpenAI()

# global messages history initialized
messages = [{"role":"system","content":"You are a helpful assistant."}]

def chat(user_input: str) -> str:
    messages.append({"role":"user","content":user_input})

    response = client.chat.completions.create(
        model="gpt-6-astra",
        messages=messages 
    )

    reply = response.choices[0].message.content 
    messages.append({"role": "assistant","content":reply})
    return reply 



# -- usage --
print(chat("Hi, my name is Chaithra."))
print(chat("What is my name ?"))

