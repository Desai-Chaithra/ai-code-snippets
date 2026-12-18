knowledge_base={
    "pricing":"Our basic plan is $799/month and the pro plan is $1,999/month.",
    "refund":"Refunds are processed within 5-7 business days to the original payment method.",
    "support":"You can reach support via email at support@example.com or call 1800-123-456."
}


def retreive_context(query: str)->str:
    """Simple keyword lookup for context retrieval."""
    query_lower=query.lower()

    for keyword, text in knowledge_base.items():
        if keyword in query_lower:
            return text 
        return "No relevant context found."