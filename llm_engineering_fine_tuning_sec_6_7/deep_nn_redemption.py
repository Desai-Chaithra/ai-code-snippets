"""
A specialized ~289M-parameter neural network can outperform much larger general frontier models on domain-specific tasks because every parameter is dedicated to that exact data distribution, trained end-to-end with task-aligned losses, and served with predictable low latency. Frontier models remain stronger for broad open-world reasoning and multi-task instruction following.

Attributes / Fields: param_count (289_000_000), domain_metric, frontier_metric, p99_latency_ms, cost_per_1k_calls.

Methods: count_parameters(), compare_accuracy(), compare_cost_latency(), route_request().

Parameters: confidence_threshold, max_latency_ms, target_domain, precision (fp32, bf16, int8).
"""

# Approach 8: Routing/comparison helper weighing a 289M domain NN against a frontier LLM
def count_params(module) -> int:
    return sum(p.numel() for p in module.parameters())

def route_or_compare(domain_score, frontier_score, latency_ms, max_latency_ms=25.0, margin=0.02):
    use_289m = (domain_score + margin >= frontier_score) and (latency_ms <= max_latency_ms)
    return {
        "selected": "289M_domain_nn" if use_289m else "frontier_llm",
        "domain_score": domain_score,
        "frontier_score": frontier_score,
        "latency_ms": latency_ms,
    }

dnn_289m = TabularDNN(in_features=16, hidden_dims=(4096, 4096, 2048), dropout=0.1)
print("Actual toy module params:", count_params(dnn_289m))
print(route_or_compare(domain_score=0.93, frontier_score=0.89, latency_ms=12.0))