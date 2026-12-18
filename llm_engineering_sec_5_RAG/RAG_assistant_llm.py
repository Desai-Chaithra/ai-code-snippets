from openai import OpenAI 

client=OpenAI()

knowledge_base = {
    "pricing": "Our basic plan is ₹799/month, and the pro plan is ₹1,999/month.",
    "refund": "Refunds are processed within 5-7 business days to the original payment method.",
    "support": "You can reach support via email at support@example.com or call 1800-123-456."
}

def retrieve_context(query: str) -> str:
    """Simple keyword lookup for context retrieval."""
    query_lower = query.lower()
    for keyword, text in knowledge_base.items():
        if keyword in query_lower:
            return text
    return "No relevant context found."


def generate_rag_response(user_query: str)->str:
    # retrieve context
    context=retrieve_context(user_query)

    # step2: construct augmented prompt
    prompt=f"""Use the following context to answer the 
    user's question accurately. If the answer is not in 
    the context, state that you do not know.
    
    Context:
    
    {context}
    
    Question: {user_query}
"""
     # Step 3: Call LLM (e.g., gpt-4o-mini / gpt-4.1-nano equivalent)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a precise knowledge assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.0,
        max_tokens=150
    )
    return response.choices[0].message.content
