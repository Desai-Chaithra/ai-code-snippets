import os 
from openai import OpenAI
from dotenv import load_dotenv

# load environment variables
load_dotenv(override=True)

client = OpenAI()

def run_first_call():

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.7,
            max_tokens=250,

            messages=[
                {"role":"system", "content":"You are a helpful and precise technical assistant."},
                {"role":"user", "cotent":"Explain what an API client does in one simple sentence."}
            ]
        )

        print(f"Model Used: {response.model}")
        print(f"Completion Text: {response.choices[0].message.content}")
        print(f"Token Usage - Prompt: {response.usage.prompt_tokens}")
        print(f"Token Usage - Completions: {response.usage.completion_tokens}")

    except Exception as error:
        print(f"API call failed: {error}")

if __name__ == "__main__":
    run_first_call()
        