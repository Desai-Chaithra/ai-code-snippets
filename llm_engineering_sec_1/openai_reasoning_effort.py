from openai import OpenAI 
import os 
from dotenv import load_dotenv

load_dotenv(override=True)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

if not client:
    raise ValueError("ERROR: OPENAI_API_KEY does not exists.")
else:
    print("openai_api_key is present.")


response = client.chat.completions.create(
    model="gpt-5", # or o3 for reasoning models
    reasoning_effort="high",
    max_completion_tokens=4000,
    messages=[
        {"role":"user","content":"Consider there is a lake, where a man would like to cross-over from one end to the other. Along with the man,"
        "There is a dog, and a cow. Now there is a boat to move them from one end to the other."
        "The twist here is, the capacity of the boat is 80 Kgs and It can travel only once from one-end to the other."
        "In such a scenario, How can the man take the dog and cow along with him at once."}
    ]
)

print(response.choices[0].message.content)
print("Token Usage: ", response.usage)
