"""
- starts from raw data to a working model.
1. problem & data
2. Prepare & split
3. Train & Tune
4. Evaluate
5. Deploy

- productionizing with MLOps turns that one-off notebook 
into a reliable system that stays accurate in production
through automated pipelines, versioning, monitoring, and retraining.

MLOps (Machine Learning Operations) is a set of practices 
that automate, manage, and streamline the entire 
machine‑learning lifecycle—from data preparation and 
model training to deployment, monitoring, and 
governance—combining ML, DevOps, and data engineering 
to ensure reliable, scalable production ML systems.
"""

def predict_price(title: str, model_fn) -> dict:
    clean_title = title.strip()
    if not clean_title:
        raise ValueError("Title cannot be empty")
    pred = float(model_fn(clean_title))
    return {"title": clean_title, "predicted_price": round(pred, 2)}

# Example dummy model function
dummy_model = lambda text: 499.0 + len(text) * 2.5
print(predict_price("Stainless Steel Kettle", dummy_model))