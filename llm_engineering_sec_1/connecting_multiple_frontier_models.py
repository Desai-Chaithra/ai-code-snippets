## OpenAI agents SDK
from openai import OpenAI
import os 
from dotenv import load_dotenv
from IPython.display import display, Markdown

load_dotenv(override=True)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
response = client.chat.completions.create(model="gpt-4o", messages=[{"role":"user","content":"Hello GPT"}])

print(response.choices[0].message.content)


## Anthropic SDK
import anthropic

client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
response = client.messages.create(model="claude-sonnet-4-5-20250929",max_tokens=300, messages=[{"role":"user","content":"Hello Claude"}])

print(response.content[0].text)


## google gemini
from google import genai

client = genai.Client(api_key=os.getenv("GEMINI_API_kEY"))
response = client.models.generate_content(model="gpt-2.5-flash", contents="Hello Gemini.")
print(response.text)