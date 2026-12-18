# Installation: pip install transformers torch torchvision torchaudio
from transformers import pipeline

# --- 1. Image Classification Pipeline ---
image_classifier = pipeline(task="image-classification", model="google/vit-base-patch16-224", device=0)
# img_url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg"
# result = image_classifier(img_url)


# --- 2. Automatic Speech Recognition (ASR) ---
asr_pipeline = pipeline(task="automatic-speech-recognition", model="openai/whisper-tiny.en", device=0)
# transcription = asr_pipeline("audio_sample.mp3")


# --- 3. Text-to-Image Diffusion Pipeline ---
from diffusers import DiffusionPipeline
import torch

# Load diffusion model for text-to-image generation on T4 GPU
diffusion_pipe = DiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5", 
    torch_dtype=torch.float16

).to("cuda")

# Generate image
image = diffusion_pipe("A futuristic data center in Hyderabad, neon cyberpunk aesthetic", num_inference_steps=25).images[0]
image.save("colab_diffusion_output.png")
print("Diffusion image generated successfully!")
