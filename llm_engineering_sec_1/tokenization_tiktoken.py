## pip install tiktoken

import tiktoken

# load tokenizer encoder for a specific model
encoder = tiktoken.encoding_for_model("gpt-4o")

text = "Hello, LLM Engineering."

# Methods encode() converts text to token IDs
tokens = encoder.encode(text)

print("Token IDs: ", tokens)
print("Total Tokens: ", len(tokens))

# method to decode() converts token IDS back to strins

decoded_text = encoder.decode(tokens)
print(f"Decoded: {decoded_text}")

