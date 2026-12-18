"""
App, Secrets, Volumes, Local vs. Cloud & Llama

"""
import modal

# 1. App, container image, persistent Volume, and Secrets
app = modal.App("price-is-right-modal")

base_image = modal.Image.debian_slim().pip_install(
    "openai", "anthropic", "pydantic", "chromadb", "scikit-learn",
    "numpy", "requests", "gradio", "torch", "transformers", "peft"
)

# Persistent storage so adapters/models/data survive container restarts
volume = modal.Volume.from_name("price-agent-storage", create_if_missing=True)
VOL_PATH = "/vol"

secrets = [
    modal.Secret.from_name("openai-secret"),
    modal.Secret.from_name("hf-secret"),
    modal.Secret.from_name("pushover-secret"),
]

# 2. Local vs. Cloud execution (.remote and .map)
@app.function(image=base_image)
def cloud_square_price(price: float) -> float:
    return round(price * 1.18, 2)  # Example GST calculation in cloud

# 3. Deploying a Llama model (or fine-tuned adapter on /vol) to Modal GPU
@app.function(image=base_image, gpu="T4", secrets=secrets, volumes={VOL_PATH: volume})
def run_llama_inference(prompt: str, model_id: str = "meta-llama/Llama-3.2-1B-Instruct") -> str:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=80)
    return tokenizer.decode(out[0], skip_special_tokens=True)

@app.local_entrypoint()
def main():
    print("Single remote:", cloud_square_price.remote(100.0))
    print("Parallel map:", list(cloud_square_price.map([100.0, 250.0, 500.0])))
    print("Llama output:", run_llama_inference.remote("Estimate price of wireless earbuds:"))