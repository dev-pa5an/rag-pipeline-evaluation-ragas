import pandas as pd
import requests
from openai import OpenAI

from config import rag_api_key, rag_base_url

df = pd.read_csv("testset/testset.csv")

client = OpenAI(api_key=rag_api_key, base_url=rag_base_url,timeout=120.0,max_retries=2)

results = []

for _, row in df.iterrows():
    user_input = row["user_input"]
    reference = row["reference"]
    
    # retrieve relevant contexts
    context_response = requests.post(
        f"{rag_base_url.rstrip('/')}/v1/context",
        headers={
            "Authorization": f"Bearer {rag_api_key}",
            "Content-Type": "application/json"
        },
        json={
            "query": user_input
        },
        timeout=120
    )
    context_response.raise_for_status()
    retrieved_data = context_response.json()
    
    retrieved_contexts = retrieved_data['contexts']
    
    # generate answers
    generated_response = requests.post(
        f"{rag_base_url.rstrip('/')}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {rag_api_key}",
            "Content-Type": "application/json"
        },
        json={
            "messages": [
                {
                    "role":"user",
                    "content":user_input   
                }
            ]
        },
        timeout=120
    )
    generated_response.raise_for_status()
    retrieved_response = generated_response.json()
    
    response = retrieved_response["choices"][0]["message"]["content"]
    
    #storing the data
    results.append({
        "user_input": user_input,
        "reference": reference,
        "retrieved_contexts": retrieved_contexts,
        "response": response
    })
    
# Convert results into a DataFrame
evaluation_df = pd.DataFrame(results)

evaluation_df.to_json(
    "evaluation_dataset.json",
    orient="records",
    indent=4
)

print(evaluation_df.head())
    
    
    
    
    
