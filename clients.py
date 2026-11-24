from openai import OpenAI, AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory

from config import api_key, base_url, model, embeddings, model_l, rag_api_key, rag_base_url

client = OpenAI(
    api_key=api_key,
    base_url=base_url,
    timeout=120.0,
    max_retries=2
)

async_client = AsyncOpenAI(
    api_key=api_key,
    base_url=base_url,
    timeout=120.0,
    max_retries=2
)

llm = llm_factory(
    model=model,
    provider="openai",
    client=client,
    max_tokens=4096
)

embeddings = embedding_factory(
    provider="openai",
    model=embeddings,
    client=async_client
)

llm_large = llm_factory(
    model=model_l,
    provider="openai",
    client=client,
    max_tokens=4096
)
