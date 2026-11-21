#!/bin/bash

# Create requirements.txt
cat > requirements.txt <<'EOF'
openai
ragas
python-dotenv
EOF

# Create .env
cat > .env <<'EOF'
API_KEY=cm_api_vzcz6Xk0EhGXNdgELuoI4DZFdk0ded27ToEcOo5MCur
BASE_URL=https://api.lehmus-ai.oulu.fi/v1

# A smaller, faster model: Model: Gemma4 26B MoE Model ID: wnofibsjlomanbprgbdp
model_small = "wnofibsjlomanbprgbdp"

# A larger model: Model: GPT OSS 120B Model ID: azsydsttjnlbfjbgqnwd
model_large = "azsydsttjnlbfjbgqnwd"

# An embedding model (for Ragas metrics that need embeddings): Model ID: sxnzyzvwqxurdogkfxoe
# Maximum input length: 512 tokens Note: this is not the embedding model used by the endpoint.
model_for_embeddings = "sxnzyzvwqxurdogkfxoe"

MODEL=model_small
EMBEDDINGS=model_for_embeddings
EOF

# Create .gitignore
cat > .gitignore <<'EOF'
.env
.venv/
__pycache__/
EOF

# Create config.py
cat > config.py <<'EOF'
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("API_KEY")
base_url = os.getenv("BASE_URL")
model = os.getenv("MODEL")
embeddings = os.getenv("EMBEDDINGS")
EOF

# Create clients.py
cat > clients.py <<'EOF'
from openai import OpenAI
from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory

from config import api_key, base_url, model, embeddings

client = OpenAI(
    api_key=api_key,
    base_url=base_url,
    timeout=10.0,
    max_retries=2
)

llm = llm_factory(
    model=model,
    provider="openai",
    client=client
)

embeddings = embedding_factory(
    provider="openai",
    model=embeddings,
    client=client
)
EOF

# Create test_connection.py
cat > test_connection.py <<'EOF'
from clients import client
from config import model

response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Hello!"}]
)

print(response.choices[0].message.content)
EOF

# Create evaluate.py
cat > evaluate.py <<'EOF'
import asyncio
from clients import llm
from ragas.metrics.collections import ContextPrecision

async def main():
    scorer = ContextPrecision(llm=llm)

    result = await scorer.ascore(
        user_input="Who is Pasan Fernando?",
        reference="Pasan Fernando is an AI Engineer.",
        retrieved_contexts=[
            "Pasan Fernando is an AI Engineer.",
            "Pasan Fernando is good at Machine Learning."
        ]
    )

    print("Context Precision:", result.value)

if __name__ == "__main__":
    asyncio.run(main())
EOF

echo "Project created successfully!"