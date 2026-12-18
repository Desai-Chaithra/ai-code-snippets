import base64
import gradio as gr
from openai import OpenAI

client = OpenAI()

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def multimodal_predict(message, history):
    # Gradio multimodal message structure contains 'text' and 'files'
    user_text = message.get("text", "")
    files = message.get("files", [])
    
    content = [{"type": "text", "text": user_text}]
    
    # If an image file is uploaded, encode it and add to payload
    if files:
        image_path = files[0] # path to uploaded temp file
        base64_image = encode_image(image_path)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
        })

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": content}],
        max_tokens=300
    )
    
    return response.choices[0].message.content

demo = gr.ChatInterface(
    fn=multimodal_predict,
    multimodal=True, # Enables image/file upload attachments
    title="Multi-Modal Vision Chatbot"
)

if __name__ == "__main__":
    demo.launch()
