from openai import OpenAI 
client = OpenAI()

def generate_sales_brpchure(company_name: str, product: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role":"system","content":"You are an expert copywriter specializing in high-conversation sales collateral."},
            {"role":"user","content":f"Create a compelling, professional sales brochure for {company_name}'s new product: {product}"}
        ],
        temperature=0.7
    )

    return response.choices[0].message.content

from openai import OpenAI
from pydantic import BaseModel

client = OpenAI()

class BrochureSchema(BaseModel):

    title: str 
    tagline: str 
    key_features: list[str]
    call_to_action: str 


def generate_json_brochure(product: str) -> BrochureSchema:
    completion = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {"role":"system","content":"Extract and structure brochure data into the requested JSON Schema"},
            {"role":"user", "content":f"Generate structured brochure data for: {product}"}
        ],

        response_format=BrochureSchema
    )

    return completion.choices[0].message.content

## chaining GPT calls
client = OpenAI()

def chained_company_brochure(company_name: str, raw_notes: str) -> str:
    step1_res = client.chat.completions.create(
        model="gpt-3.5-turbo",
         messages=[
            {"role": "system", "content": "Extract 3 core value propositions and the primary target audience from the raw notes."},
            {"role": "user", "content": raw_notes}
        ]
    )
    extracted_insights = step1_res.choices[0].message.content

    # Step 2: Generate final corporate brochure using extracted insights
    step2_res = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a senior marketing director. Write a polished corporate brochure based on the provided insights."},
            {"role": "user", "content": f"Company: {company_name}\n\nExtracted Insights:\n{extracted_insights}"}
        ]
    )
    return step2_res.choices[0].message.content

## building a brochure generator with streaming results
from openai import OpenAI

client = OpenAI()

def stream_brochure(prompt: str):
    stream = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a creative copywriter."},
            {"role": "user", "content": prompt}
        ],
        stream=True
    )
    
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)


    