from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n===", "\n\n", "\n", " ", ""],
)


def load_documents(knowledge_base_path: str) -> list[Document]:
    base = Path(knowledge_base_path)
    if not base.exists():
        raise FileNotFoundError(f"Knowledge base folder not found: {knowledge_base_path}")

    documents = []
    for path in sorted(base.glob("*.txt")):
        content = path.read_text(encoding="utf-8")
        documents.append(Document(page_content=content, metadata={"source": path.name}))

    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    return _SPLITTER.split_documents(documents)
