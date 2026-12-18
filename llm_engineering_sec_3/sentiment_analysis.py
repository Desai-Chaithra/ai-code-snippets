# pip install transformers datasets huggingface_hub

from transformers import pipeline
from datasets import load_dataset
from huggingface_hub import login 

# using transformers pipeline (sentiment analysis)
classifier=pipeline("semtiment-analysis", model="distilbert-uncased-finetuned-sst-2")
result=classifier("Hugging Face makes AI engineering  effortless!")
print(f"Pipeline result: {result}")

# using datasets (load open dataset)
# dataset=load_dataset("imdb",split="train[:5]")
# print(f"Dataset sample: ", dataset[0])