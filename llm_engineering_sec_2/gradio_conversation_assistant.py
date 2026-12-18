import gradio as gr 
from openai import OpenAI 

client=OpenAI()

def respond(message, history):
    # history is a lists:[[user_msg1, bot_msg1], [user_msg2, bot_msg2],...]
    messages=[{"role":"system","content":"You are a helpful assistant."}]

    for human, assistant in history:
        messages.append({"role":"user","content":human})
        messages.append({"role":"assistant","content":assistant})

    messages.append({"role":"user","content":message})

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages
    )

    return response.choices[0].message.content 

demo=gr.ChatInterface(
    fn=respond,
    title="My First ChatBot", 
    description="Conversational assistant built with gradio and openai."
)

if __name__ == "__main__":
    demo.launch()
