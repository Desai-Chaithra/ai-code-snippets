import json 
from openai import OpenAI

client = OpenAI()

if not client:
    raise ValueError("ERROR: OPENAI_API_KEY is not present.")
else:
    print("OPENAI_API_kEY is present and working.")


# define custom tools
def addition(num1: int, num2: int):
    return json.dumps({"result": num1 + num2})

def multiply(num1: int, num2: int):
    return json.dumps({"result": num1 * num2})


## define tool structures
TOOLS = [
    # 1st tool - addition
    {
        "type":"function",
        "function":{
            "name":"addition",
            "description": "performs addition operation over 2 integers.",
            "parameters":{
                "type":"object",
                "properties":{
                    "num1":{"type":"integer","description": "The first integer value."},
                    "num2":{"type":"integer","description":"The second integer value."}
                },
                "required":["num1","num2"]
            }
        }
    },
{
    "type":"function",
    "function":{
        "name":"multiply",
        "description":"Performs multiplication over 2 integers.",
        "parameters":{
            "type":"object",
            "properties":{
                "num1":{"type":"integer","description":"First Integer."},
                "num2":{"type":"integer","description":"Second Integer."}
            },
            "required":["num1","num2"]
        }
    }
}
]


def run_agent(user_query: str):
    messages=[{"role":"user","content":user_query}]

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=TOOLS,
        tool_choice="auto"
    )

    response_message = response.choices[0].message

    if response_message.tool_calls:
        messages.append(response_message)

        for tool_call in response_message.tool_calls:
            if tool_call.function.name == "addition":
                args = json.loads(tool_call.function.arguments)

                tool_result = addition(num1=args.get("num1"), num2=args.get("num2"))

            elif tool_call.function.name == "multiply":
                args = json.loads(tool_call.function.arguments)

                tool_result = multiply(num1=args.get("num1"), num2=args.get("num2"))
            else:
                tool_result = "TOOLS not found."

            messages.append({
                "role":"tool",
                "tool_call_id":tool_call.id,
                "content":tool_result
            })

    # second api call
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages 
    )

    return response.choices[0].message.content 



print(run_agent("what is the addition of 20 and 10 ?"))


    


    