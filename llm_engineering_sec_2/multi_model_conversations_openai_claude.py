import os 
from openai import OpenAI
import ollama

# initialize respective clients
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
ollama_client = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")


def multi_model_debate(topic: str):
    print(f"Step1: OpenAI Generates Initial Draft on '{topic}'")
    gpt_response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role":"system","content":"You are a pragmatic software engineer."},
            {"role":"user","content":f"Write a bried architectural argument for {topic}."}
        ],
        temperature=0.5
    )

    draft = gpt_response.choices[0].message.content 
    print(f"GPT Draft:\n{draft}\n")

    print("Step2: Ollama Critiques and improves the draft")
    ollama_response = ollama_client.chat.completions.create(
        model="llama3.2",
        max_tokens=400,
        messages=[
            {"role":"user","content":f"Review the following architectural draft, Identify any flaws, security risks, or scalability bottlenecks, then provide an improved version:\n\n{draft}."}
        ]
    )

    critique_and_revision = ollama_response.choices[0].message.content
    print(f"Ollama critique & Revision:\n{critique_and_revision}")



if __name__ == "__main__":
    multi_model_debate("Microservices vs Monoliths in AI Agents.")