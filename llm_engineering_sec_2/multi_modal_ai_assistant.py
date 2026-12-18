import gradio as gr
from openai import OpenAI

client = OpenAI()

def multimodal_tool_assistant(message, history):
    # Gradio messages structure handling text and uploaded files
    user_text = message.get("text", "")
    files = message.get("files", [])
    
    content = [{"type": "text", "text": user_text}]
    if files:
        # Handle uploaded attachment processing here
        pass

    messages = [{"role": "system", "content": "You are a versatile multimodal assistant."}]
    for h in history:
        messages.append({"role": "user" if h["role"] == "user" else "assistant", "content": h["content"]})
    messages.append({"role": "user", "content": content})

    response = client.chat.completions.create(model="gpt-4o", messages=messages)
    return response.choices[0].message.content

demo = gr.ChatInterface(fn=multimodal_tool_assistant, multimodal=True, title="Universal Assistant")
