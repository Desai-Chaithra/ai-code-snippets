import gradio as gr 
import os 
from openai import OpenAI

client = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")

def custom_auth(username, password):
    # custom authentication logic (e.g check database)
    allowed_users = {"admin":"secret123", "chaithra":"pass456"}
    return allowed_users.get(username) == password

def gpt_query(prompt, model_choice):
    response = client.chat.completions.create(
        model=model_choice,
        messages=[{"role":"user", "content":prompt}],
        temperature=0.7
    )
    return response.choices[0].message.content


with gr.Blocks() as demo:
    gr.Markdown("### Secure GPT Workspace")
    model_dropdown=gr.Dropdown(choices=["gpt-40-mini", "llama3.2","gpt-4o"], value="llama3.2", label="Select Model")
    prompt_input=gr.Textbox(label="User Prompt", lines=3)
    submit_btn=gr.Button("Generate")
    output_box=gr.Markdown(label="Response")
    submit_btn.click(fn=gpt_query, inputs=[prompt_input, model_dropdown], outputs=output_box)

demo.launch(auth=custom_auth, auth_message="Enter your credentials to access GPT")