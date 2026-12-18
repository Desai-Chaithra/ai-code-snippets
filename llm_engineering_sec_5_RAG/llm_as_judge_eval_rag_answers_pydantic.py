import os 
from typing import Literal
from openai import OpenAI
from pydantic import BaseModel, Field

class RAGEvaluationsGrade(BaseModel):
    reasoning: str = Field(description="Step-by-step analysis comparing context against the generated answer.")
    
    faithfulness_score: Literal[0, 1] = Field(description="1 if all claims are fully supported by context, 0 if any hallucination exists.")
    
    answer_relevance_score: Literal[0, 1] = Field(description="1 if the answer directly addresses the query, 0 otherwise.")


def evaluate_rag_output(
        client: OpenAI,
        query: str,
        context: str,
        answer: str,
        model: str = "gpt-4o-mini",
) -> RAGEvaluationsGrade:
    prompt = f"""Query: {query}
    Retrieved Context: {context}
    Generated Answer: {answer}

    Audit the answer for faithfulness and relevance based strictly on the context."""


    completion = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role":"system",
                "content":"You are a strict RAG evaluation auditor.",
            },
            {
                "role":"user",
                "content":prompt 
            },
        ],
        response_format=RAGEvaluationsGrade,
        temperature=0.0,
    )

    message = completion.choices[0].message

    if message.refusal:
        raise ValueError(f"Model refused evaluation: {message.refusal}")
    if message.parsed is None:
        raise ValueError("Failed to parse structured evaluation response.")


    return message.parsed



if __name__=="__main__":
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY in your environment before running.")

    openai_client = OpenAI()
    grade = evaluate_rag_output(
        client = openai_client,
        query = "What is the warranty period?",
        context = "Products come with a 2-year limited warranty.",
        answer = "The warranty period is 2 years."
    )

    print(f"Faithfulness: {grade.faithfulness_score}")
    print(f"Relevance: {grade.answer_relevance_score}")
    print(f"Reason: {grade.reasoning}")

