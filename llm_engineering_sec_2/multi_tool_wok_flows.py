import json
from openai import OpenAI

client = OpenAI()

# Define multiple tools
def calculate_expression(expression: str) -> str:
    return str(eval(expression))

def get_exchange_rate(currency: str) -> str:
    rates = {"USD": 86.5, "EUR": 91.3}
    return json.dumps({
        "currency": currency,
        "rate_in_inr": rates.get(currency, 80.0)
    })


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate_expression",
            "description": "Calculates a mathematical expression and returns the result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"}
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_exchange_rate",
            "description": "Gets the exchange rate of a currency against INR.",
            "parameters": {
                "type": "object",
                "properties": {
                    "currency": {"type": "string"}
                },
                "required": ["currency"]
            }
        }
    }
]



def run_agentic_workflow(user_query: str):
    messages=[{"role":"user","content":user_query}]
    response = client.chat.completions.create(model="gpt-4o-mini",messages=messages, tools=TOOLS, tool_choice="auto")

    msg = response.choices[0].message

    if msg.tool_calls:
        messages.append(msg)
        for tool_call in msg.tool_calls:
            name = tool_call.function.name 
            args = json.loads(tool_call.function.arguments)

            # route to respective tool 
            result = calculate_expression(args["expression"]) if name == "calculate_expression" else get_exchange_rate(args["currency"])
            messages.append({"role":"tool","tool_call_id":tool_call.id,"content":result})

            final_response = client.chat.completions.create(model="gpt-4o-mini", messages=messages)
            return final_response.choices[0].message.content 

        return msg.content