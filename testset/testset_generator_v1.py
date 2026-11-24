import argparse
import sys
from pathlib import Path

# Add project root to sys.path so clients and config can be imported from anywhere
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from ragas.run_config import RunConfig
from ragas.testset import TestsetGenerator
from ragas.testset.graph import KnowledgeGraph
from ragas.testset.synthesizers import (
    MultiHopAbstractQuerySynthesizer,
    MultiHopSpecificQuerySynthesizer,
    SingleHopSpecificQuerySynthesizer,
)

from clients import embeddings, llm

DEFAULT_KG_PATH = Path(__file__).resolve().parent / "knowledge_graph.json"
DEFAULT_OUTPUT_CSV = Path(__file__).resolve().parent / "testset.csv"


def get_source_document_mapper(kg: KnowledgeGraph):
    """Build a lookup function that maps context snippets back to their source document filename."""
    chunk_to_source = {}
    for rel in kg.relationships:
        if rel.type == "child":
            source_doc = rel.source.properties.get("document_metadata", {}).get("source", "")
            chunk_text = rel.target.properties.get("page_content", "")
            if chunk_text and source_doc:
                chunk_to_source[chunk_text[:100]] = Path(source_doc).name

    # Also map full document nodes in case a whole doc was referenced
    for node in kg.nodes:
        if node.type.name == "DOCUMENT":
            source_doc = node.properties.get("document_metadata", {}).get("source", "")
            doc_text = node.properties.get("page_content", "")
            if doc_text and source_doc:
                chunk_to_source[doc_text[:100]] = Path(source_doc).name

    def find_source_docs(contexts):
        if not contexts or not isinstance(contexts, list):
            return "Unknown"
        sources = set()
        for ctx in contexts:
            prefix = str(ctx)[:100]
            if prefix in chunk_to_source:
                sources.add(chunk_to_source[prefix])
            else:
                for mapped_prefix, source_name in chunk_to_source.items():
                    if mapped_prefix[:50] in str(ctx):
                        sources.add(source_name)
                        break
        return "; ".join(sorted(sources)) if sources else "Unknown"

    return find_source_docs


def generate_testset(
    kg_path: Path = DEFAULT_KG_PATH,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
    testset_size: int = 10,
    max_workers: int = 4,
):
    """Generate evaluation testset from the knowledge graph and save to CSV."""
    if not kg_path.exists():
        raise FileNotFoundError(
            f"Knowledge graph not found at {kg_path}. "
            "Please run testset/test_pipeline.py first to build the graph."
        )

    print(f"Loading knowledge graph from {kg_path}...")
    kg = KnowledgeGraph.load(str(kg_path))
    print(f"Loaded Knowledge Graph: {len(kg.nodes)} nodes, {len(kg.relationships)} relationships.")

    # Configure query synthesizers tailored to the properties in our KnowledgeGraph:
    # - SingleHop targets chunk keyphrases
    # - MultiHopAbstract uses summary_similarity relations and keyphrases concepts
    # - MultiHopSpecific uses keyphrases_overlap relations and keyphrases
    query_distribution = [
        (SingleHopSpecificQuerySynthesizer(llm=llm, property_name="keyphrases"), 0.5),
        (
            MultiHopAbstractQuerySynthesizer(
                llm=llm,
                relation_property="summary_similarity",
                abstract_property_name="keyphrases",
            ),
            0.25,
        ),
        (
            MultiHopSpecificQuerySynthesizer(
                llm=llm,
                relation_type="keyphrases_overlap",
                property_name="keyphrases",
            ),
            0.25,
        ),
    ]

    print(f"\nInitializing TestsetGenerator for {testset_size} samples...")
    generator = TestsetGenerator(
        llm=llm,
        embedding_model=embeddings,
        knowledge_graph=kg,
    )

    run_config = RunConfig(max_workers=max_workers)

    testset = generator.generate(
        testset_size=testset_size,
        query_distribution=query_distribution,
        run_config=run_config,
        raise_exceptions=False,
    )

    df = testset.to_pandas()

    if df.empty:
        print("Warning: No testset samples were generated.")
        return df

    # Add source document mapping to fulfill assignment requirements
    map_sources = get_source_document_mapper(kg)
    if "reference_contexts" in df.columns:
        df["source_document"] = df["reference_contexts"].apply(map_sources)

    # Save to CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(output_csv), index=False)
    print(f"\nSuccessfully generated {len(df)} test samples!")
    print(f"Saved test dataset to: {output_csv}")

    pd.set_option("display.max_colwidth", 200)
    print("\nGenerated Test Set Preview:")
    cols_to_show = [c for c in ["synthesizer_name", "user_input", "reference", "source_document"] if c in df.columns]
    print(df[cols_to_show].to_string())

    if "reference_contexts" in df.columns and len(df) > 0 and len(df.loc[0, "reference_contexts"]) > 0:
        print("\nReference contexts of first row:")
        for c in df.loc[0, "reference_contexts"]:
            print("  -", str(c)[:300].replace("\n", " "), "...")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Ragas testset from knowledge graph.")
    parser.add_argument(
        "--kg",
        type=Path,
        default=DEFAULT_KG_PATH,
        help="Path to the knowledge_graph.json file (default: testset/knowledge_graph.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Path to save the generated testset CSV (default: testset/testset.csv)",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=10,
        help="Number of test scenarios/samples to generate (default: 10)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Maximum parallel workers (default: 4)",
    )

    args = parser.parse_args()
    generate_testset(
        kg_path=args.kg,
        output_csv=args.output,
        testset_size=args.size,
        max_workers=args.workers,
    )
