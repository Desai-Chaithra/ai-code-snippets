import gradio as gr 
from openai import OpenAI

client = OpenAI()

def respond_messages(message, history):
    # history uses standard openai dict format: [{"role":"user","content":"..."}]
    messages = [{"role":"system","content":"You are a helpful assistant."}]
    messages.extend(history)
    messages.append({"role":"user","content":message})

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages 
    )

    return response.choices[0].message.content 

demo = gr.ChatInterface(
    fn=respond_messages,
    type="messages",
    title="OpenAI Schema ChatBot"
)
