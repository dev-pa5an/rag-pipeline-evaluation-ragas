import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TESTSET_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(TESTSET_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTSET_ROOT))

from ragas.testset.graph import KnowledgeGraph
from ragas.testset import TestsetGenerator
from clients import llm, embeddings
from persona_generator import personas
from testset.query_distributions_generator import (
    query_distribution_singlehop_specific,
    query_distribution_multihop_specific,
    query_distribution_multihop_abstract
)


DEFAULT_KG_PATH = Path(__file__).resolve().parent / "knowledge_graph.json"
kg = KnowledgeGraph.load(DEFAULT_KG_PATH)

generator = TestsetGenerator(
    llm=llm,
    embedding_model=embeddings,
    knowledge_graph=kg,
    persona_list=personas
)

# testset_singlehop_specific = generator.generate(testset_size=10, query_distribution=query_distribution_singlehop_specific)
# testset_multihop_specific = generator.generate(testset_size=10, query_distribution=query_distribution_multihop_specific)
testset_multihop_abstract = generator.generate(testset_size=10, query_distribution=query_distribution_multihop_abstract)


DEFAULT_TESTSET_PATH_SINGLEHOP_SPECIFIC = Path(__file__).resolve().parent / "tests" / "test_singlehop_specific.csv"
DEFAULT_TESTSET_PATH_MULTIHOP_SPECIFIC = Path(__file__).resolve().parent / "tests" / "test_multihop_specific.csv"
DEFAULT_TESTSET_PATH_MULTIHOP_ABSTRACT = Path(__file__).resolve().parent / "tests" / "test_multihop_abstract.csv"

testset = testset_multihop_abstract
DEFAULT_TESTSET_PATH = DEFAULT_TESTSET_PATH_MULTIHOP_ABSTRACT
testset.to_csv(DEFAULT_TESTSET_PATH)

print(f"Testset saved to: {DEFAULT_TESTSET_PATH}")