from ragas.testset.transforms import (
    apply_transforms,
    HeadlinesExtractor,
    HeadlineSplitter,
    SummaryExtractor,
    EmbeddingExtractor,
    KeyphrasesExtractor,
    CosineSimilarityBuilder,
    OverlapScoreBuilder,
)
from clients import llm, embeddings
from .node_creator import kg


def show(label):
    print(f"--- after {label}: {len(kg.nodes)} nodes, {len(kg.relationships)} relationships")
    for n in kg.nodes[:3]:
        props = {k: str(v)[:60] for k, v in n.properties.items() if k != "page_content"}
        print(f"    {n.type.name}: {list(props)}")


if __name__ == "__main__":
    apply_transforms(kg, [HeadlinesExtractor(llm=llm)])
    show("HeadlinesExtractor")
    apply_transforms(kg, [HeadlineSplitter(min_tokens=300, max_tokens=1500)])
    show("HeadlineSplitter")
    apply_transforms(kg, [SummaryExtractor(llm=llm), KeyphrasesExtractor(llm=llm)])
    show("Summary + Keyphrases")
    apply_transforms(kg, [EmbeddingExtractor(
        embedding_model=embeddings,
        property_name="summary_embedding",
        embed_property_name="summary",
    )])
    show("EmbeddingExtractor")
    apply_transforms(kg, [
        CosineSimilarityBuilder(property_name="summary_embedding",
                                new_property_name="summary_similarity", threshold=0.5),
        OverlapScoreBuilder(property_name="keyphrases", new_property_name="overlap_score"),
    ])
    show("relationship builders")
    kg.save("knowledge_graph.json")