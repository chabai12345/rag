"""Text/Markdown Loader implementation.

Handles .txt and .md files, reading content directly as-is.
Markdown files are kept in their native format for downstream splitter processing.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from src.core.types import Document
from src.libs.loader.base_loader import BaseLoader

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown"}


class TextLoader(BaseLoader):
    """Loader for plain text and Markdown files.
    
    Reads the file content directly. For .md/.markdown files the content
    is kept as Markdown so the downstream splitter (RecursiveCharacterTextSplitter
    with Markdown separators) can leverage the structure.
    
    Configuration:
        encoding: File encoding to use (default: utf-8)
    """

    def __init__(self, encoding: str = "utf-8", **kwargs):
        """Initialize TextLoader.
        
        Args:
            encoding: File encoding to use (default: utf-8).
            **kwargs: Ignored (compatibility with LoaderFactory kwargs).
        """
        self.encoding = encoding

    def load(self, file_path: str | Path) -> Document:
        """Load and return a text/Markdown file as a Document.
        
        Args:
            file_path: Path to the .txt or .md file.
            
        Returns:
            Document with the full file content as text.
            
        Raises:
            FileNotFoundError: If the file doesn't exist.
            ValueError: If the extension is not supported.
            RuntimeError: If reading fails.
        """
        path = self._validate_file(file_path)
        ext = path.suffix.lower()

        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. "
                f"TextLoader supports: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )

        doc_type = "markdown" if ext in {".md", ".markdown"} else "text"
        doc_hash = self._compute_file_hash(path)
        doc_id = f"doc_{doc_hash[:16]}"

        try:
            text = path.read_text(encoding=self.encoding)
        except Exception as e:
            raise RuntimeError(f"Failed to read {path}: {e}") from e

        metadata = {
            "source_path": str(path),
            "doc_type": doc_type,
            "doc_hash": doc_hash,
        }

        # Extract a title from the first line or first heading
        title = self._extract_title(text, doc_type)
        if title:
            metadata["title"] = title

        return Document(id=doc_id, text=text, metadata=metadata)

    @staticmethod
    def _compute_file_hash(file_path: Path) -> str:
        """Compute SHA256 hash of file content."""
        import hashlib
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    @staticmethod
    def _extract_title(text: str, doc_type: str) -> Optional[str]:
        """Extract a sensible title from the document content."""
        lines = text.split("\n")
        # For Markdown: first `# ` heading
        if doc_type == "markdown":
            for line in lines[:20]:
                line = line.strip()
                if line.startswith("# "):
                    return line[2:].strip()
        # Fallback: first non-empty line
        for line in lines[:10]:
            line = line.strip()
            if line:
                return line[:80]
        return None
