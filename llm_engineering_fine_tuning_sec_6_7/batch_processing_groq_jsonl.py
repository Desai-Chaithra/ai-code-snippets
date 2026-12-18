"""
packages thousands of LLM requests into a JSON lines (.jsonl) file
- JSONL - one valid JSON object per line, each linked by a unique custom id 
"""

import json
from groq import Groq

client = Groq()  # uses GROQ_API_KEY from environment

# 1. Write JSONL input file (1 JSON object per line)
jsonl_path = "batch_input.jsonl"
requests = [
    {
        "custom_id": "req-1",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": "llama-3.1-8b-instant",
            "messages": [{"role": "user", "content": "Reply with one word: fast or slow."}],
        },
    },
    {
        "custom_id": "req-2",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": "llama-3.1-8b-instant",
            "messages": [{"role": "user", "content": "Give a 5-word tip for clean data."}],
        },
    },
]

with open(jsonl_path, "w", encoding="utf-8") as f:
    for item in requests:
        f.write(json.dumps(item) + "\n")

# 2. Upload JSONL and start batch job
with open(jsonl_path, "rb") as f:
    uploaded = client.files.create(file=f, purpose="batch")

batch = client.batches.create(
    input_file_id=uploaded.id,
    endpoint="/v1/chat/completions",
    completion_window="24h",
)
print("Batch ID:", batch.id, "| Status:", batch.status)

# 3. Later, once batch.status == "completed":
# content = client.files.content(batch.output_file_id).text
# for line in content.splitlines():
#     res = json.loads(line)
#     print(res["custom_id"], res["response"]["body"]["choices"][0]["message"]["content"])