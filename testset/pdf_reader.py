from langchain_community.document_loaders import PyPDFLoader

pdf_path = "testset/papers/001 - Attention Is All You Need.pdf"
pages = PyPDFLoader(pdf_path).load()
text = "\n".join(p.page_content for p in pages)
print(f"[1] Document: {len(pages)} pages, {len(text)} characters")
print(text[:300].replace("\n", " "), "...\n")