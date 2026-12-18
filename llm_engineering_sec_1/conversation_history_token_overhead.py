import tiktoken

def count_conversation_tokens(messages:list[dict], model: str="gpt-4o-mini") -> int:
    encoder = tiktoken.encoding_for_model(model)
    total_tokens = 0

    # openai messages formatting
    tokens_per_message = 3

    for message in messages:
        total_tokens += tokens_per_message
        for k, v in message.items():
            total_tokens += len(encoder.encode(str(v)))

    total_tokens += 3
    return total_tokens


chat_history = [
    {"role":"system","content":"You are a helpful assistant."},
    {"role":"user","content":"Hi, my name is Chaithra."},
    {"role":"assistant","content":"Hello Chaithra, How can I help you?"},
    {"role":"user","content":"What is my name?"}
]

print("Total conversation tokens send to API: ", count_conversation_tokens(chat_history))