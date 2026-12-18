"""
4. gradio_platform.py — Multi-Model Calls, Gradio UI & DealAgentFramework
Covers: Multi-model AI platform (fan-out calls across models), finalizing the agentic workflow, and serving the Price Is Right UI + DealAgentFramework via Modal web endpoints.
"""
import modal
from openai import OpenAI
from modal_setup import app, base_image, secrets

# 9. DealAgentFramework tying RAG + structured deal check + multi-model calls together
class DealAgentFramework:
    def __init__(self, models: list[str] | None = None):
        self.models = models or ["gpt-4o-mini", "gpt-4o"]
        self.client = OpenAI()

    def multi_model_estimate(self, item_desc: str) -> list[dict]:
        outputs = []
        for m in self.models:
            r = self.client.chat.completions.create(
                model=m,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": "Return a short price estimate and 1-line reason."},
                    {"role": "user", "content": item_desc},
                ],
            )
            outputs.append({"model": m, "response": r.choices[0].message.content.strip()})
        return outputs

@app.function(image=base_image, secrets=secrets)
@modal.concurrent(max_inputs=20)
@modal.web_server(port=7860)
def price_is_right_ui():
    import subprocess
    import gradio as gr

    framework = DealAgentFramework()

    def predict_ui(item_text: str) -> str:
        results = framework.multi_model_estimate(item_text)
        return "\n".join(f"[{x['model']}] {x['response']}" for x in results)

    demo = gr.Interface(
        fn=predict_ui,
        inputs=gr.Textbox(label="Describe product & deal price"),
        outputs=gr.Textbox(label="Agent & Multi-Model Evaluation"),
        title="The Price Is Right - Agentic Deal Platform",
    )
    demo.launch(server_name="0.0.0.0", server_port=7860, prevent_thread_lock=True)