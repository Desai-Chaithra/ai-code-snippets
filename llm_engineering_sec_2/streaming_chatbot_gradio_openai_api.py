## imports 
import gradio as gr 
from openai import OpenAI

client = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")

def stream_respond(message, history):
    messages = [{"role":"system","content":"You are a helpful assistant."}]

    for human, assistant in history:
        messages.append({"role":"user","content":human})
        messages.append({"role":"assistant","content":assistant})

    messages.append({"role":"user","content":message})

    # request streaming from openai API
    stream = client.chat.completions.create(
        model="llama3.2",
        messages=messages,
        stream=True 
    )

    partial_text = ""
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        partial_text += delta 
        yield partial_text


demo = gr.ChatInterface(
    fn=stream_respond,
    title="Streaming AI Chatbot",
    description="Real-time token streaming with Gradio and OpenAI"
)

if __name__=="__main__":
    demo.launch()