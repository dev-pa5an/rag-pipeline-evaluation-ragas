from .pdf_reader import text, pdf_path
from ragas.testset.graph import KnowledgeGraph, Node, NodeType

kg = KnowledgeGraph()
kg.nodes.append(
    Node(
        type=NodeType.DOCUMENT,
        properties={"page_content": text, "document_metadata": {"source": pdf_path}},
    )
)
print(f"Knowledge graph starts with {len(kg.nodes)} node (the whole paper)\n")