from transformers import pipeline 

classifier=pipeline(
    task="sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-dec",
    device=0
)

# 2.run inference on single or batch inputs
texts=[
    "Hugging Face pipelines make NLP engineering incredibly seamless!",
    "The model failed to converge on the validation set."
]

results=classifier(texts)
for text, res in zip(texts, results):
    print(f"Text: {text}\nPrediction:{res['label']} (Confidence: {res['score']:.4f}\n)")
    