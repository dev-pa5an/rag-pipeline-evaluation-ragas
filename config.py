import os
from dotenv import load_dotenv

load_dotenv()

# 1. test set generation
api_key = os.getenv("API_KEY")
base_url = os.getenv("BASE_URL")
model = os.getenv("MODEL")
embeddings = os.getenv("EMBEDDINGS")

# 2. generate RAG pipeline responses
rag_api_key = os.getenv("RAG_API_KEY")
rag_base_url = os.getenv("RAG_BASE_URL")

# 3. evaluate rag end point on evaluation_dataset
model_l = os.getenv("MODEL_L")