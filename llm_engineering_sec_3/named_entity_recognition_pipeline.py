from transformers import pipeline

# --- 1. Named Entity Recognition (NER) ---
ner_pipeline = pipeline(task="ner", model="dbmdz/bert-large-cased-finetuned-conll03-english", device=0, aggregation_strategy="simple")
text = "Chaithra Desai works as an AI Engineer in Anantapur, Andhra Pradesh."

entities = ner_pipeline(text)
print("--- NER Entities ---")
for ent in entities:
    print(f"{ent['entity_group']}: {ent['word']} (Score: {ent['score']:.2f})")

# --- 2. Extractive Question Answering ---
qa_pipeline = pipeline(task="question-answering", model="deepset/roberta-base-squad2", device=0)
context = "Chaithra Desai completed her Bachelor of Technology in Computer Science and Engineering from Srinivasa Ramanujan Institute of Technology in 2026."
question = "Where did Chaithra graduate from?"

answer = qa_pipeline(question=question, context=context)
print("\n--- Q&A Answer ---")
print(f"Answer: {answer['answer']} (Confidence: {answer['score']:.4f})")
