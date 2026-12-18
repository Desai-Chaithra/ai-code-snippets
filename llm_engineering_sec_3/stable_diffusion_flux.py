## Running stable diffusion XL SDXL:

# Installation: pip install diffusers transformers accelerate torch torchvision
import torch
from diffusers import StableDiffusionXLPipeline

# 1. Load SDXL base pipeline in fp16 precision
pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16,
    variant="fp16"
).to("cuda")

# Optional: Enable memory optimization for limited VRAM
# pipe.enable_model_cpu_offload()

# 2. Generate image
prompt = "A futuristic cyberpunk street in Tokyo at night, neon lights, highly detailed, 8k resolution"
image = pipe(
    prompt=prompt,
    num_inference_steps=30,
    guidance_scale=7.5,
    width=1024,
    height=1024
).images[0]

# 3. Save output
image.save("sdxl_output.png")
print("SDXL Image generated and saved successfully!")

## Running FLUX.1 (Fast 4-Step Schnell Model) 

# Installation: pip install diffusers transformers accelerate sentencepiece protobuf torch
import torch
from diffusers import FluxPipeline

# 1. Load FLUX.1-schnell (optimized for fast local generation)
# Use bfloat16 for stable transformer training/inference on modern GPUs
pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    torch_dtype=torch.bfloat16
).to("cuda")

# Enable CPU offloading if running on a standard 16GB T4/L4 Colab instance to prevent OOM
pipe.enable_model_cpu_offload()

# 2. Generate image
prompt = "A minimalist cozy coffee shop interior with warm amber lighting, cinematic photo, photorealistic"
image = pipe(
    prompt=prompt,
    num_inference_steps=4,  # Schnell requires only 4 steps
    guidance_scale=0.0,     # Schnell operates best with 0.0 guidance
    width=1024,
    height=1024
).images[0]

# 3. Save output
image.save("flux_output.png")
print("FLUX Image generated and saved successfully!")
