import sys
from pathlib import Path

# Add project root to sys.path so clients and config can be imported from any working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_community.document_loaders import PyPDFLoader
from ragas.run_config import RunConfig
from ragas.testset.graph import KnowledgeGraph, Node, NodeType
from ragas.testset.transforms import (
    CosineSimilarityBuilder,
    EmbeddingExtractor,
    HeadlinesExtractor,
    HeadlineSplitter,
    KeyphrasesExtractor,
    OverlapScoreBuilder,
    SummaryExtractor,
    apply_transforms,
)

from clients import embeddings, llm

PAPERS_FOLDER = Path(__file__).resolve().parent / "papers"
OUTPUT_KG_PATH = Path(__file__).resolve().parent / "knowledge_graph.json"

kg = KnowledgeGraph()


def load_papers_to_graph(papers_folder: Path = PAPERS_FOLDER, graph: KnowledgeGraph = None) -> KnowledgeGraph:
    """Load all PDF documents from the specified folder into the KnowledgeGraph."""
    if graph is None:
        graph = KnowledgeGraph()

    pdf_files = sorted(papers_folder.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {papers_folder}")
        return graph

    for pdf_count, pdf_path in enumerate(pdf_files, start=1):
        pages = PyPDFLoader(str(pdf_path)).load()
        text = "\n".join(p.page_content for p in pages)

        print(f"\nDocument {pdf_count}/{len(pdf_files)}: {pdf_path.name}")
        print(f"Pages: {len(pages)}, Characters: {len(text)}")
        print("Creating a node and add pdf texts to the page content -->")

        graph.nodes.append(
            Node(
                type=NodeType.DOCUMENT,
                properties={
                    "page_content": text,
                    "document_metadata": {"source": str(pdf_path)},
                },
            )
        )
        print("Node was successfully created!")

    return graph


def get_paper_transformations(llm_instance=None, embedding_instance=None):
    """Returns the list of transformations for processing paper documents in Ragas."""
    _llm = llm_instance or llm
    _embeddings = embedding_instance or embeddings

    return [
        HeadlinesExtractor(llm=_llm),
        HeadlineSplitter(min_tokens=300, max_tokens=1000),
        SummaryExtractor(llm=_llm),
        KeyphrasesExtractor(llm=_llm),
        EmbeddingExtractor(
            embedding_model=_embeddings,
            property_name="summary_embedding",
            embed_property_name="summary",
        ),
        CosineSimilarityBuilder(
            property_name="summary_embedding",
            new_property_name="summary_similarity",
            threshold=0.5,
        ),
        OverlapScoreBuilder(
            property_name="keyphrases",
            new_property_name="overlap_score",
        ),
    ]


class PaperTransformation(list):
    """Sequence of graph transformations for processing paper nodes in a KnowledgeGraph.

    Inherits from list so it can be passed directly to apply_transforms(kg, transforms).
    """

    def __init__(self, llm_instance=None, embedding_instance=None):
        super().__init__(get_paper_transformations(llm_instance, embedding_instance))

    def apply(self, target_kg: KnowledgeGraph, run_config: RunConfig = RunConfig(max_workers=4)):
        """Apply all transformations to the target knowledge graph."""
        return apply_transforms(kg=target_kg, transforms=self, run_config=run_config)


if __name__ == "__main__":
    # 1. Load PDFs into knowledge graph
    kg = load_papers_to_graph(PAPERS_FOLDER, graph=kg)
    print(f"\nLoaded {len(kg.nodes)} document nodes into knowledge graph.")

    # 2. Apply transformations
    print("\nApplying transformations to knowledge graph...")
    transformation = PaperTransformation()
    apply_transforms(kg=kg, transforms=transformation, run_config=RunConfig(max_workers=4))

    # 3. Save knowledge graph
    kg.save(str(OUTPUT_KG_PATH))
    print(f"\nKnowledge graph saved successfully to {OUTPUT_KG_PATH}")
