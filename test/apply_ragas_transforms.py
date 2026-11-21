from ragas.testset.graph import KnowledgeGraph
from ragas.testset.transforms.extractors import NERExtractor
from ragas.testset.transforms.relationship_builders.traditional import JaccardSimilarityBuilder
from ragas.testset.transforms import apply_transforms

from clients import llm
from .pdf_to_nodes import nodes

kg = KnowledgeGraph(nodes=nodes)

# Initialize an Extractor and Relationship Builder
extractor = NERExtractor(llm=llm)
rel_builder = JaccardSimilarityBuilder(
    property_name="entities",
    new_property_name="entity_jaccard_similarity",
)

# Apply transforms to populate entities and establish node links
transforms = [extractor, rel_builder]
apply_transforms(kg, transforms)
kg.save("test/knowledge_graph.json")

# Check extracted entities on the first node
print("Node 1 Entities:", kg.nodes[0].properties.get("entities"))
print()

# Check relationships established between nodes
print("Number of relationships created:", len(kg.relationships))
if kg.relationships:
    print("Sample relationship:", kg.relationships)