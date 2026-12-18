import json 
import os 
from openai import OpenAI

client =  OpenAI()

HISTORY_FILE = "chat_history.json"

# load existing history JSON or start fresh
messages = (
    json.load(open(HISTORY_FILE,"r", encoding="utf-8")) if os.path.exists(HISTORY_FILE)
    else [{"role":"system", "content":"You are a helpful assistant"}])

def persistent_chat(user_input: str):
    messages.append({"role":"user","content":user_input})

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages 
    )

    reply = response.choices[0].message.content 
    messages.append({"role":"assistant","content":reply})

    # save this updated history to disk instantly
    json.dump(messages, open(HISTORY_FILE, "w",encoding="utf-8"), indent=2)
    return reply


## usage
print(persistent_chat("Remember this code: ALPHA-99"))
## even if you restart the script, the next line will remember it:
print(persistent_chat("What is the code:"))