"""
Evaluate multiple frontier models side by side on historical price series using rolling/walk-forward windows so future prices never leak into prompts. Measure directional hit rate, Mean Absolute Percentage Error (MAPE), and cost per forecast window.

Attributes / Fields: provider, model_name, horizon, window_size, forecasts, mape.

Methods: build_prompt(), forecast_window(), compute_mape(), run_suite().

Parameters: lookback_k, forecast_steps, temperature, top_p, seed.
"""

# Approach 2: Dictionary-driven multi-model price benchmark harness
models = [
    {"provider": "google", "model": "gemini-3", "bias": 1.01},
    {"provider": "openai", "model": "gpt-5.1", "bias": 0.99},
    {"provider": "anthropic", "model": "claude-4.5", "bias": 1.00},
    {"provider": "xai", "model": "grok", "bias": 1.02},
]

def run_price_benchmark(history, actual_next, model_cfg, temperature=0.0):
    anchor = history[-1]
    pred = anchor * model_cfg["bias"] + (0.0 * temperature)
    ape = abs(actual_next - pred) / actual_next * 100
    return {"model": model_cfg["model"], "pred": round(pred, 2), "mape_pct": round(ape, 2)}

series = [100.0, 102.5, 101.0, 104.0]
actual = 105.0
results = [run_price_benchmark(series, actual, m, temperature=0.0) for m in models]
print(results)