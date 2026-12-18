import os 
from openai import OpenAI
from pydantic import BaseModel, Field

assert os.getenv("OPENAI_API_KEY"), "Set OPENAI_API_KEY before running."

client = OpenAI()

class GroundednessGrade(BaseModel):
    reasoning: str = Field(
        description="Step-by-step check of whether claims match context."
    )
    score: int = Field(
        description="1 if completely grounded in context, 0 if hallucinated."
    )


def judge_faithfulness(context: str, answer: str) -> GroundednessGrade:
    prompt = (
        f"Context: {context}\n\n"
        f"Answer:\n{answer}\n\n"
        "Is the answer strictly supported by the context?"
    )
# parse handles strict JSON schema formatting
# if create() is used then we need to call json.loads()
    completion = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {
                "role":"system",
                "content":"You are a strict RAG hallucination auditor."
            },
            {
                "role":"user",
                "content":prompt
            }
        ],
        response_format=GroundednessGrade,
        temperature=0.0
    )

    message = completion.choices[0].message 

    if message.refusal:
        raise RuntimeError(f"Model refused evaluation: {message.refusal}")
    if message.parsed is None:
        raise RuntimeError("Failed to parse Groundedness Grade response.")

    return message.parsed


if __name__=="__main__":
    grade=judge_faithfulness(
        context="Server uptime SLA is 99.9%",
        answer="We guarantee 99.9% uptime and free credits."
    )
    print(f"Score: {grade.score} | Reason: {grade.reasoning}")