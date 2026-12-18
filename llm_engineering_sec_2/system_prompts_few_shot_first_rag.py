from openai import OpenAI

client = OpenAI()

def advanced_prompting_demo(user_query: str, retrieved_context: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.3,
        messages=[
            # 1. System Prompt (Persona & Rules)
            {
                "role": "system",
                "content": "You are a precise technical assistant. Answer strictly using the provided context."
            },
            # 2. Few-Shot Examples (Steering output formatting)
            {
                "role": "user",
                "content": "What is Python?"
            },
            {
                "role": "assistant",
                "content": "Category: Language | Paradigm: Multi-paradigm, dynamic | Purpose: General-purpose programming."
            },
            # 3. RAG Context Injection + User Query
            {
                "role": "user",
                "content": f"Context:\n{retrieved_context}\n\nQuestion: {user_query}"
            }
        ]
    )
    return response.choices[0].message.content
