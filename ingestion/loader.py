"""Document loaders for PDF, TXT, and directory sources."""
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document


class DocumentLoader:
    """Load documents from a file or directory into LangChain Documents."""

    _SUPPORTED_SUFFIXES = {".pdf", ".txt"}

    def load_file(self, path: str | Path) -> list[Document]:
        """Load a single PDF or TXT file."""
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return PyPDFLoader(str(path)).load()
        if suffix == ".txt":
            return TextLoader(str(path), encoding="utf-8").load()
        raise ValueError(f"Unsupported file type: {suffix}")

    def load_directory(self, path: str | Path, glob: str = "**/*") -> list[Document]:
        """Load every supported file under a directory."""
        docs: list[Document] = []
        for file in sorted(Path(path).glob(glob)):
            if file.is_file() and file.suffix.lower() in self._SUPPORTED_SUFFIXES:
                docs.extend(self.load_file(file))
        return docs
