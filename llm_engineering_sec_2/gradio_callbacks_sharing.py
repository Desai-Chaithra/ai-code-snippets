import gradio as gr 

def update_greeting(name, intensity):
    return  f"Hello {name}!" + ("!" * int(intensity))


with gr.Blocks() as demo:
    name_input = gr.Textbox(label="Your Name")
    slider = gr.Slider(minimum=1, maximum=5, value=1, step=1, label="Excitement Level")
    output_text = gr.Textbox(label="Output Greeting")
    
    # Dynamic Callback: Triggers whenever slider or text input changes
    name_input.change(fn=update_greeting, inputs=[name_input, slider], outputs=output_text)
    slider.change(fn=update_greeting, inputs=[name_input, slider], outputs=output_text)

if __name__ == "__main__":
    # Generates local & temporary public URL
    demo.launch(share=True, server_port=7860)
