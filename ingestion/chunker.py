"""Document chunking strategies."""
from typing import Literal

from langchain_core.documents import Document
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)

Strategy = Literal["fixed", "recursive"]


class Chunker:
    """Split documents into smaller chunks for embedding."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        strategy: Strategy = "recursive",
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy

    def split(self, documents: list[Document]) -> list[Document]:
        """Split documents according to the configured strategy."""
        if self.strategy == "fixed":
            splitter = CharacterTextSplitter(
                chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
            )
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
            )
        return splitter.split_documents(documents)
