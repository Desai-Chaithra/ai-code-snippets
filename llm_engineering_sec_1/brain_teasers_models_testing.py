import os
from openai import OpenAI
import anthropic
from google import genai

puzzle = "A man pushes his car to a hotel and tells the owner he's bankrupt. Why?"

# 1. OpenAI / DeepSeek (via OpenAI-compatible endpoint)
def test_openai_compatible(base_url, api_key, model):
    client = OpenAI(base_url=base_url, api_key=api_key)
    res = client.chat.completions.create(model=model, messages=[{"role": "user", "content": puzzle}])
    return res.choices[0].message.content

# 2. Claude
def test_claude():
    client = anthropic.Anthropic()
    res = client.messages.create(model="claude-3-5-sonnet-20241022", max_tokens=200, messages=[{"role": "user", "content": puzzle}])
    return res.content[0].text

# 3. Gemini
def test_gemini():
    client = genai.Client()
    res = client.models.generate_content(model="gemini-2.5-flash", contents=puzzle)
    return res.text

if __name__ == "__main__":
    print("--- Claude ---\n", test_claude())

# print("--- Gemini ---\n", test_gemini())
# # DeepSeek via compatible client:
# # print("--- DeepSeek ---\n", test_openai_compatible("https://api.deepseek.com/v1", os.getenv("DEEPSEEK_API_KEY"), "deepseek-chat"))

