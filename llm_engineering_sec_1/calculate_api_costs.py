
def calculate_api_cost(prompt_tokens: int, completion_tokens: int, model: str = "gpt-4o-mini") -> float:
    # Pricing per 1M tokens (hypothetical standard rates)
    pricing = {
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-4o": {"input": 2.50, "output": 10.00}
    }
    
    rates = pricing.get(model, pricing["gpt-4o-mini"])
    
    input_cost = (prompt_tokens / 1_000_000) * rates["input"]
    output_cost = (completion_tokens / 1_000_000) * rates["output"]
    
    return input_cost + output_cost

total_cost = calculate_api_cost(prompt_tokens=1500, completion_tokens=300, model="gpt-4o-mini")
print(f"Estimated API Call Cost: ${total_cost:.6f}")

