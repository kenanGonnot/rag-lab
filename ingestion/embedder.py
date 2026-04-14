"""Embedding generation via OpenAI."""
from langchain_openai import OpenAIEmbeddings


class Embedder:
    """Wrapper around OpenAIEmbeddings for the project's embedding model."""

    def __init__(self, model: str, api_key: str) -> None:
        self.model = model
        self._client = OpenAIEmbeddings(model=model, api_key=api_key)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document texts."""
        return self._client.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        return self._client.embed_query(text)

    @property
    def client(self) -> OpenAIEmbeddings:
        """Return the underlying LangChain embeddings client."""
        return self._client
