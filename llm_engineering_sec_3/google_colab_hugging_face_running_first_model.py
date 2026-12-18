# install requried packages
# !pip install transformers torch acclerate

import os 
from huggingface_hub import login
from transformers import AutoTokenizer, AutoModelForCasualLM

## Authenticate securely using Colab secret (or direct string)
# in colab, store your token in the left sidebar key icon under name 'HF_TOKEN'
from google.colab import userdata
try:
    hf_token=userdata.get('HF_TOKEN')
    login(token=hf_token)
except Exception:
    print("Colab secret not found. Pass directly token if running locally.")


# 3. load a lightweight model and tokenizer onto GPU
model_id=AutoModelForCasualLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16
    device_map="auto"
)

# generate text inference
inputs=tokenizer("Explain gradient descent in one sentence:", return_tensors="pt").to("cuda")
outputs=model.generate(**inputs, max_new_tokens=60)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))