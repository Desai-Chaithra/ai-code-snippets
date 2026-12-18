import os 
from datasets import Dataset 
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness
)

## ensuring your api key is set in the env
assert os.getenv("OPENAI_API_KEY"), "Set OPENAI_API_KEY before running evaluation."

# prepare evaluation dataset
eval_data = {
    "question": ["What is the refund window for annual plans?"],
    "answer": ["Annual plans can be refunded within 14 days of purchase."],
    "contexts": [
        [
            "Policy 4.2: Customers on annual billing are eligible for a full refund"
            " within 14 days."
        ]
    ],
    "ground_truth": ["14 days from the date of purchase."],
}
dataset = Dataset.from_dict(eval_data)


# configure judge llm and embeddings (temperaturue, for repeatable scores)
evaluator_llm = LangchainLLMWrapper(
    ChatOpenAI(model="gpt-4o-mini", temperature=0)
)

evaluator_embeddings = LangchainEmbeddingsWrapper(
    OpenAIEmbeddings(model="text-embedding-3-small")
)

# run evaluation across retrieval and generation metrics
results = evaluate(
    dataset=dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    llm=evaluator_llm,
    embeddings=evaluator_embeddings
)

print(results)
print(results.to_pandas())