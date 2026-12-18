import gradio as gr 
from openai import OpenAI

client = OpenAI()


def predict(message, history):
    """
    message: current user input string
    history: list of lists [[usr_msg, bot_msg]], past turns
    """

    # convert gradio history to OpenAI messages format
    messages = [{"role":"system","content":"You are a helpful assistant."}]

    for human, assistant in history:
        messages.append({"role":"user", "content":human})
        messages.append({"role":assistant, "content":assistant})

    messages.append({"role":"user","content":message})

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages 
    )

    return response.choices[0].message.content

# Launch local web interface

demo = gr.ChatInterface(
    fn=predict,
    title="My First AI Chatbot",
    description="Ask me anything"
)

if __name__ == "__main__":
    demo.launch()
