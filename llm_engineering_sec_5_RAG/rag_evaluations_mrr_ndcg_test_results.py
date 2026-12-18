import gradio as gr
ṇ

def run_evaluation_suite(k_value: int):
  # Mock evaluation pipeline run across a golden dataset
  results_summary = f"""
    ### Evaluation Complete (Top-{k_value})
    * **Mean MRR:** 0.82
    * **Mean NDCG@{k_value}:** 0.78
    * **Total Test Cases:** 50
    * **Passed (Score >= 0.8):** 43 / 50
    
    #### Failed Test Cases:
    - Query #14: Low ranking for technical spec lookup (MRR: 0.25)
    - Query_29: Missing context chunk for billing exception
    """
  return results_summary


with gr.Blocks(title="RAG Evaluation Dashboard") as demo:
  gr.Markdown("## RAG Pipeline Evaluation & Metrics Runner")
  with gr.Row():
    slider_k = gr.Slider(
        minimum=1, maximum=10, value=5, step=1, label="Evaluation Top-K"
    )
    btn_run = gr.Button("Run Evaluation Suite", variant="primary")

  output_markdown = gr.Markdown(label="Results Summary")
  btn_run.click(fn=run_evaluation_suite, inputs=slider_k, outputs=output_markdown)

if __name__ == "__main__":
  demo.launch()
