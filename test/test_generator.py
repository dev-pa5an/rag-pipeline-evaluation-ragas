from ragas.testset import TestsetGenerator
from clients import llm, embeddings
from .apply_ragas_transforms import kg

# 1. Initialize the generator
generator = TestsetGenerator(
    llm=llm,                  # your Ragas LLM instance (e.g., OpenAI / Gemini)
    embedding_model=embeddings,
    knowledge_graph=kg
)

# 2. Synthesize test scenarios from your knowledge graph
testset = generator.generate(
    testset_size=10,          # number of evaluation queries to generate
)

# 3. Convert to pandas DataFrame and export to CSV
df = testset.to_pandas()
print(df.head())
df.to_csv("rag_testset.csv", index=False)