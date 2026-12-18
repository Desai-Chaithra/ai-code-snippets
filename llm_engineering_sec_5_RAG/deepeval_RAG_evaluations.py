import os 
from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

assert os.getenv("OPENAI_API_KEY"), "Set OPENAI_API_KEY before running evaluation."

# define a test case
test_case = LLMTestCase(
    input="What is the refund window for annual plans?",
    actual_output="Annual plans can be refunded within 14 days.",
    retrieval_context=[
        "Policy 4.2: Annual billing is eligible for a refund within 14 days."
    ],
)

# initialize metrics with pass or fail thresholds
faithfulness = FaithfulnessMetric(
    threshold=0.8,
    model="gpt-4o-mini",
    include_reason=True
)

relevancy = AnswerRelevancyMetric(
    threshold=0.8,
    model="gpt-4o-mini",
    include_reason=True
)

# execute test evaluation
evaluation_result = evaluate(
    test_cases=[test_case],
    metrics=[faithfulness, relevancy]
)