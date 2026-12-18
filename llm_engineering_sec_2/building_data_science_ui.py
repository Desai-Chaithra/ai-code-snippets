import gradio as gr
import numpy as np

def calculate_stats(numbers_str):
    arr = np.array([float(x) for x in numbers_str.split(",")])
    return f"Mean: {arr.mean():.2f}", f"Std: {arr.std():.2f}"

# --- Way A: gr.Interface (Fastest) ---
demo_interface = gr.Interface(
    fn=calculate_stats,
    inputs=gr.Textbox(label="Numbers (comma-separated)", value="10, 20, 30"),
    outputs=[gr.Textbox(label="Mean"), gr.Textbox(label="Standard Deviation")],
    title="Data Science Calculator"
)

# --- Way B: gr.Blocks (Custom Grid Layout) ---
with gr.Blocks(title="Custom Layout") as demo_blocks:
    gr.Markdown("## Data Science Analyzer")
    with gr.Row():
        input_box = gr.Textbox(label="Enter Data", value="1, 2, 3, 4, 5")
        btn = gr.Button("Calculate", variant="primary")
    with gr.Row():
        out_mean = gr.Textbox(label="Mean")
        out_std = gr.Textbox(label="Std Dev")
        
    btn.click(fn=calculate_stats, inputs=input_box, outputs=[out_mean, out_std])

if __name__ == "__main__":
    demo_blocks.launch()
