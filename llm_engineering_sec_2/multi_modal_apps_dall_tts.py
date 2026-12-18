import os
import gradio as gr 
from openai import OpenAI

client = OpenAI()

def generate_multimodal_assets(prompt: str):
    # generate impage with dall-e-3
    img_res = client.images.generate(model="dall-e-3", prompt=prompt, size="1024x1024", quality="standard",n=1)
    img_url = img_res.data[0].url 

    # generate speech with tts
    speech_path="output.mp3"
    response = client.audio.speech.create(model="tts-1",voice="alloy",input=f"Here is your generated concept for: {prompt}")
    response.with_streaming_response.method(speech_path)

    return img_url, speech_path

with gr.Blocks() as demo:
    gr.Markdown("## DALL-E-3 & TTS Multi-Modal Generator")
    prompt_input = gr.Textbox(label="Creative Prompt")
    btn = gr.Button("Generate Assets")
    
    with gr.Row():
        img_output = gr.Image(label="Generated Image")
        audio_output = gr.Audio(label="Spoken Summary", type="filepath")
        
    btn.click(fn=generate_multimodal_assets, inputs=prompt_input, outputs=[img_output, audio_output])

if __name__ == "__main__":
    demo.launch()
