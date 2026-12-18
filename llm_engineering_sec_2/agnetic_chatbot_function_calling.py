import json 
from openai import OpenAI

client = OpenAI()

# define a local pytohn function
def get_current_weather(location: str, unit: str = "celsius") -> str:
    # Simluated weather lookup
    return json.dumps({"location":location, "temperature":"24", "unit":unit, "condition":"Sunny"})

# define tool schema for the LLM
tools = [
    {
        "type":"function",
        "function":{
            "name":"get_current_weather",
            "description":"Get the current weather for a given city.",
            "parameters":{
                "type":"object",
                "properties":{
                    "location":{"type":"string", "description":"The city and state, e.g., Hyderabad, India."},
                    "unit":{"type":"string","enum":["celsius", "fahrenheit"]}
                },
                "required":["location"]
            }
        }
    }
]

def run_agent(user_query: str):
    messages = [{"role":"system","content":user_query}]

    # step3: send query and tool definitions to model
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=tools,
        tool_choice="auto"
    )

    response_message = response.choices[0].message 

    # step 4: check if model wants to call a function
    if response_message.tool_calls:
        messages.append(response_message) # append assistant tool call

        for tool_call in response_message.tool_calls:
            if tool_call.function.name == "get_current_weather":
                args=json.loads(tool_call.function.arguments)

                # execute local function
                tool_result = get_current_weather(location=args.get("location"))

                # append tool execution result back to messages
                messages.append({
                    "role":"tool",
                    "tool_call_id":tool_call.id,
                    "content":tool_result
                })

        # step5: get final synthesized response from model incorporating tool data 
        final_response=client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages
        )

        return final_response.choices[0].message.content 

    return response_message.content


print(run_agent("What's weather like in Anantapur right now ?"))
            