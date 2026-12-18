import json
from openai import OpenAI

client = OpenAI()

# Simulated database lookup tool
def get_user_profile(user_id: str):
    return json.dumps({"user_id": user_id, "name": "Chaithra", "role": "Data Scientist"})

tools_definition = [
    {
        "type": "function",
        "function": {
            "name": "get_user_profile",
            "description": "Fetch user profile details given a user ID.",
            "parameters": {
                "type": "object",
                "properties": {"user_id": {"type": "string"}},
                "required": ["user_id"]
            }
        }
    }
]

def execute_tool_loop(query: str):
    messages = [{"role": "user", "content": query}]
    
    # Step 1: Model evaluates whether to call a tool
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=tools_definition,
        tool_choice="auto"
    )
    
    msg = response.choices[0].message
    if msg.tool_calls:
        messages.append(msg) # Append assistant tool request
        for tool_call in msg.tool_calls:
            if tool_call.function.name == "get_user_profile":
                args = json.loads(tool_call.function.arguments)
                tool_output = get_user_profile(args["user_id"])
                
 # Step 2: Feed tool result back to model for final synthesis
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_output
                })
        
        final_res = client.chat.completions.create(model="gpt-4o-mini", messages=messages)
        return final_res.choices[0].message.content
    return msg.content

print(execute_tool_loop("Can you fetch the profile for user_id 800?"))
