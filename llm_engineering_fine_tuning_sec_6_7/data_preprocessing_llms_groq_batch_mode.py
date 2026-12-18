"""
data pre-processing with LLMs and Groq Batch mode uses an LLM 
asynchronously in batches to clean, normalize, extract attributres, or label
messy text fields(liek noisy product titles or descriptions) before training
or indexing-saving cost and avoiding synchronous rate-limit bottlenecks.

1. pre-processing: extracting brand/pack-size/specs, standardizing units, fixing formatting, or flagging bad rows.
2. Batch mode: submit a file of independent prompts -> wait for asynchronous compeltion -> download and parse structured results 
(JSON / schmea) and merge back into your dataset
- Commands or jobs are collected into a batchm runs without interactive input.

3. comon request:
model, messages ([{"role": "system", ...}, {"role": "user", ...}]), temperature (keep low, e.g., 0.0–0.2, for consistent extraction), response_format (JSON mode / schema when supported). 
"""

import json 

rows = [
    {"id":"p1","raw_title": "BrandX 2pk Glass Jars 500ml."},
    {"id":"p2","raw_title": "UltraFast Kettle 1.5 Ltr - Silver"}
]

system_prompt = (
    "Extract product attributes as JSON with keys: item, brand, quantity."
    "Use null if unknown."
)

# each row becomes one batch-ready task payload
tasks = [
    {
        "customer_id":r["id"],
        "methods":"POST",
        "url":"/v1/chat/completions",
        "body":{
            "model":"llama3.2",
            "temperature":0.0,
            "messages":[
                {"role":"system","content":system_prompt},
                {"role":"user","content":r["raw_title"]}
            ]
        }
    }
    for r in rows
]

print("Prepared tasks:", len(tasks))
print(json.dumps(tasks[0], indent=2))