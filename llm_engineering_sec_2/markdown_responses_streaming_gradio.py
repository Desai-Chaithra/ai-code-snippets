import os 
import gradio as gr 
from openai import OpenAI 

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))



def stream_gpt_response(message, history):
    messages=[{"eole":"system","content":"You respond using clear Markdown."}]

    for msg in history:
        messages.append(msg)

    messages.append({"role":"user","content":message})

    stream = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        stream=True
    )

    partial_response = ""
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        partial_response += delta 
        yield partial_response


demo = gr.ChatInterface(
    fn=stream_gpt_response,
    # type="messages",
    title="Streaming Markdown AI Assistant"
)

demo.launch()