import os

from langchain_openai import OpenAIEmbeddings


EMBEDDING_MODEL = "text-embedding-3-small"


def get_embedding_model() -> OpenAIEmbeddings:
    """Return the OpenAI embedding model used by the Pinecone RAG pipeline."""
    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key or openai_key.startswith("paste_your"):
        raise RuntimeError(
            "OPENAI_API_KEY is required for embeddings. "
            "Set it in your .env file before running the app."
        )

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    try:
        embeddings.embed_query("health check")
    except Exception as exc:
        raise RuntimeError(f"Failed to initialize OpenAI embeddings: {exc}") from exc

    return embeddings
