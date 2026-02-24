import os
import time

from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from rag.document_loader import load_documents, split_documents
from rag.embeddings import get_embedding_model


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if not value or value.startswith("paste_your"):
        raise RuntimeError(f"{name} is required. Set it in your .env file.")
    return value


class RAGRetriever:
    def __init__(self, knowledge_base_path: str):
        self.index_name = os.getenv("PINECONE_INDEX_NAME", "context-rag-agent")
        self.default_k = int(os.getenv("RAG_TOP_K", "3"))

        self.embedding_model = get_embedding_model()
        self.pc = Pinecone(api_key=_required_env("PINECONE_API_KEY"))

        self._ensure_index()

        self.vector_store = PineconeVectorStore(
            index_name=self.index_name,
            embedding=self.embedding_model,
        )

        self._ingest_documents(knowledge_base_path)

    def _ensure_index(self) -> None:
        if self.index_name in set(self.pc.list_indexes().names()):
            return

        self.pc.create_index(
            name=self.index_name,
            dimension=len(self.embedding_model.embed_query("dimension test")),
            metric="cosine",
            spec=ServerlessSpec(
                cloud=os.getenv("PINECONE_CLOUD", "aws"),
                region=os.getenv("PINECONE_REGION", "us-east-1"),
            ),
        )

        for _ in range(60):
            info = self.pc.describe_index(self.index_name)
            status = getattr(info, "status", {})
            ready = status.get("ready") if isinstance(status, dict) else getattr(status, "ready", False)
            if ready:
                return
            time.sleep(1)

        raise RuntimeError(f"Pinecone index '{self.index_name}' was not ready in time.")

    def _ingest_documents(self, knowledge_base_path: str) -> None:
        documents = split_documents(load_documents(knowledge_base_path))
        if not documents:
            raise FileNotFoundError(f"No .txt files found in: {knowledge_base_path}")

        ids = [
            f"{doc.metadata.get('source', 'unknown')}-{i}"
            for i, doc in enumerate(documents)
        ]
        self.vector_store.add_documents(documents, ids=ids)

    def search(self, query: str, num_results: int = 3) -> str:
        k = num_results if num_results > 0 else self.default_k
        docs = self.vector_store.as_retriever(search_kwargs={"k": k}).invoke(query)

        return "\n".join(
            f"--- Retrieved Chunk {i} (from: {doc.metadata.get('source', 'Unknown')}) ---\n"
            f"{doc.page_content}\n"
            for i, doc in enumerate(docs, start=1)
        )
