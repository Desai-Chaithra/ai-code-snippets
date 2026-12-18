import torch

# check if CUDA/GPU is accessible

if torch.cuda.is_available():
    print(f"GPU Available:{torch.cuda.get_device_name(0)}")
else:
    print("No GPU detectef. Switch in Colab settings.")