"""Factory for creating Loader instances based on file extension.

Provides a single entry point::

    loader = LoaderFactory.create("report.pdf")
    doc = loader.load("report.pdf")

The factory examines the file extension and instantiates the appropriate
loader.  When a new loader type is added, register it in ``_EXTENSION_MAP``.
"""

from __future__ import annotations

from pathlib import Path

from src.libs.loader.base_loader import BaseLoader
from src.libs.loader.pdf_loader import PdfLoader
from src.libs.loader.text_loader import TextLoader


# Map file extensions (lowercase, including dot) to loader classes.
# The first matching extension wins; keep order from most- to least-specific.
_EXTENSION_MAP: dict[str, type[BaseLoader]] = {
    ".pdf": PdfLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
    ".markdown": TextLoader,
}


class LoaderFactory:
    """Picks the right loader for a given file path based on extension."""

    @classmethod
    def create(cls, file_path: str | Path, **loader_kwargs) -> BaseLoader:
        """Create a loader suitable for *file_path*.

        Args:
            file_path: Path to the document that will be loaded.
            **loader_kwargs: Extra keyword arguments forwarded to the loader
                constructor (e.g. ``extract_images=True`` for PDF).

        Returns:
            An instance of the matching loader.

        Raises:
            ValueError: If the file extension is not supported.
        """
        path = Path(file_path)
        ext = path.suffix.lower()

        loader_class = _EXTENSION_MAP.get(ext)
        if loader_class is None:
            supported = ", ".join(sorted(_EXTENSION_MAP.keys()))
            raise ValueError(
                f"Unsupported file extension '{ext}'. "
                f"Supported: {supported}"
            )

        return loader_class(**loader_kwargs)

    @classmethod
    def get_supported_extensions(cls) -> list[str]:
        """Return the list of supported file extensions (including dot)."""
        return sorted(_EXTENSION_MAP.keys())
