from ragas.testset.graph import Node
from langchain_community.document_loaders import PyPDFLoader

loader= PyPDFLoader(file_path="test/papers/001 - Attention Is All You Need.pdf")

pages = loader.load()

nodes = [
    Node(
        properties={
            "page_content": page.page_content,
            "metadata": page.metadata
        }
    )
    for page in pages
    # Node(
    #     properties={
    #         "page_content": "Time dilation occurs when an object moves close to the speed of light, causing time to pass slower relative to a stationary observer. This phenomenon is a key prediction of Einstein's special theory of relativity."
    #     }
    # ),
]
print(f"number of nodes : {len(nodes)}")
print(nodes[0].properties["page_content"][:300]) # First 300 characters
print(nodes[0].properties["metadata"])