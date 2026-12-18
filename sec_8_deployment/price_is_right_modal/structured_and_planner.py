"""
3. structured_and_planner.py — Pydantic Schemas, Deal Scanner, Pushover & Planner Agent
Covers: Structured outputs with Pydantic & constrained decoding, deal scanner, parsing + Pushover notification agent, planning agents with tool orchestration, and autonomous planner with tool calling.
"""

import json
import modal
import requests
from openai import OpenAI
from pydantic import BaseModel, Field
from modal_setup import app, base_image, secrets

# 6. Pydantic schemas for structured output & constrained decoding
class DealEvaluation(BaseModel):
    item_name: str
    listed_price: float
    fair_price: float
    is_great_deal: bool
    discount_pct: float = Field(ge=0.0, le=100.0)

class PlanStep(BaseModel):
    step_id: int
    tool_name: str
    argument: str

class ExecutionPlan(BaseModel):
    goal: str
    steps: list[PlanStep]

# 7. Pushover alert helper
def send_pushover(title: str, message: str, user_key: str, api_token: str) -> dict:
    resp = requests.post(
        "https://api.pushover.net/1/messages.json",
        data={"token": api_token, "user": user_key, "title": title, "message": message},
        timeout=15,
    )
    return resp.json()

# 8. Deal scanner + autonomous planner with tool calling
TOOLS = {
    "get_fair_price": lambda item: 250.0 if "headphones" in item.lower() else 100.0,
    "check_stock": lambda item: "In stock (14 units)",
}

@app.function(image=base_image, secrets=secrets)
def scan_deal_and_plan(listing_text: str) -> dict:
    oai = OpenAI()

    # Constrained structured output for deal parsing
    parsed = oai.beta.chat.completions.parse(
        model="gpt-4o-mini",
        response_format=DealEvaluation,
        messages=[
            {"role": "system", "content": "Extract deal details and estimate fair price."},
            {"role": "user", "content": listing_text},
        ],
    )
    deal: DealEvaluation = parsed.choices[0].message.parsed

    # Autonomous planner + tool orchestration loop
    tool_schemas = [
        {
            "type": "function",
            "function": {
                "name": "run_lookup_tool",
                "description": "Run get_fair_price or check_stock for an item",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tool_name": {"type": "string", "enum": ["get_fair_price", "check_stock"]},
                        "item": {"type": "string"},
                    },
                    "required": ["tool_name", "item"],
                },
            },
        }
    ]
    msgs = [{"role": "user", "content": f"Verify fair price and stock for: {deal.item_name}"}]
    msg = oai.chat.completions.create(model="gpt-4o-mini", messages=msgs, tools=tool_schemas).choices[0].message
    tool_outputs = []
    if msg.tool_calls:
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)
            out = TOOLS[args["tool_name"]](args["item"])
            tool_outputs.append({args["tool_name"]: out})

    return {"deal": deal.model_dump(), "tool_outputs": tool_outputs}

@app.local_entrypoint()
def main():
    res = scan_deal_and_plan.remote("Flash sale: Wireless Headphones at $175.00!")
    print(json.dumps(res, indent=2))