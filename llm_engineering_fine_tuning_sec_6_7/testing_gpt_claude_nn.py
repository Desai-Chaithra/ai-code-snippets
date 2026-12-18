"""
compare small/frontier LLMs against a trained neural 
network(for ex, an MLP or tabular network) on the same 
benchmarks split using identical evaluation metrics such as 
accuracy, MAE, or latency. LLMs excel at zero-shot/few-shot pattern
heuristics and text/context reasoning, while dedicated neural
nets optimize continuous decision boundaries on structured data.

Attributes / Fields: model_id, prompt_template, test_split, predictions, latency_ms, metric_score.

Methods: predict_llm(), predict_nn(), score_predictions(), benchmark_latency().

Parameters: temperature (keep 0.0 for deterministic evaluation), max_tokens, batch_size, epochs (for NN), learning_rate (for NN).
"""

import time
import numpy as np 
import torch.nn as nn

# approach1: functional wrapper comparing LLM vs NN predictions
def eval_llm(texts, model_name):
    # similated deterministic output score per item
    return np.array([len(t)% 2 for t in texts], dtype=float)


class TinyNN:
    def __init__(self, weights, bias):
        self.weights = np.array(weights, dtype=float)
        self.bias = float(bias)
        self.last_latency_ms = 0.0

    def forward(self, x):
        t0 = time.perf_counter()
        out = (x @ self.weights + self.bias > 0).astype(float)
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        return out

    

X_test = np.array([[1.2, -0.5], [0.1, 0.9], [-1.0, -0.2]])
y_test = np.array([1.0, 1.0, 0.0])

nn_model = TinyNN(weights=[0.8, 1.1], bias = -0.1)

nn_preds = nn_model.forward(X_test)
llm_preds = eval_llm(["a", "bc", "def"], model_name="gpt-4o-mini")

print("NN MAE:", np.mean(np.abs(y_test - nn_preds)), "ms:", nn_model.last_latency_ms)
print("LLM MAE:", np.mean(np.abs(y_test - llm_preds)))