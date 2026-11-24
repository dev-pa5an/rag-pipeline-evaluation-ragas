import sys
from pathlib import Path
ROOT_PROJECT = Path(__file__).resolve().parent.parent
if str(ROOT_PROJECT) not in sys.path:
    sys.path.insert(0, str(ROOT_PROJECT))
from config import rag_base_url, rag_api_key

import pandas as pd
import requests
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--index", type=int, required=True)
args = parser.parse_args()
i = args.index

testset_names = ["test_singlehop_specific.csv", "test_multihop_specific.csv", "test_multihop_abstract.csv", "quantitative-trading-qa.csv"]

TESTSET_PATH = Path(__file__).resolve().parent.parent / "testset" / "tests" / testset_names[i]

df = pd.read_csv(TESTSET_PATH)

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
    
    retrieved_contexts = [context['text'] for context in retrieved_data['contexts']]
    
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
evalset_names = ["evaltest_singlehop_specific.csv", "evaltest_multihop_specific.csv", "evaltest_multihop_abstract.csv", "evalset_outofscope.csv"]
EVALSET_PATH = Path(__file__).resolve().parent / "tests" / evalset_names[i]

evaluation_df.to_json(
    EVALSET_PATH,
    orient="records",
    indent=4
)
    
    
    
    
    
