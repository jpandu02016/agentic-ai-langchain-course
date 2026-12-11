"""Document loaders for the Northwind knowledge base (Session 2).

Every loader follows LangChain's standard interface, BaseLoader:
    - lazy_load() yields Documents one at a time (we implement this)
    - load()      returns a list (BaseLoader gives us this for free)

Why write our own? The old catch-all package `langchain-community` was
archived in June 2026. For big jobs you would pick a dedicated integration
package (for example langchain-docling or langchain-unstructured). For our
course the file types are simple, so ~100 lines of our own code teach the
interface AND keep the project light.
"""
from __future__ import annotations

import csv
import os
import urllib.request
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from pypdf import PdfReader


class TextFileLoader(BaseLoader):
    """One .txt or .md file -> one Document."""

    def __init__(self, path: str | Path, encoding: str = "utf-8"):
        self.path = Path(path)
        self.encoding = encoding

    def lazy_load(self) -> Iterator[Document]:
        text = self.path.read_text(encoding=self.encoding)
        yield Document(
            page_content=text,
            metadata={"source": str(self.path.name), "type": self.path.suffix.lstrip(".")},
        )


class PdfLoader(BaseLoader):
    """One PDF -> one Document PER PAGE (the page number goes in the metadata)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def lazy_load(self) -> Iterator[Document]:
        reader = PdfReader(self.path)
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:  # skip empty pages
                yield Document(page_content=text, metadata={"source": self.path.name, "type": "pdf", "page": number})


class CsvRowLoader(BaseLoader):
    """One CSV file -> one Document PER ROW, written as 'column: value' lines."""

    def __init__(self, path: str | Path, id_column: str | None = None):
        self.path = Path(path)
        self.id_column = id_column

    def lazy_load(self) -> Iterator[Document]:
        with open(self.path, newline="", encoding="utf-8") as f:
            for row_no, row in enumerate(csv.DictReader(f), start=1):
                content = "\n".join(f"{key}: {value}" for key, value in row.items())
                metadata = {"source": self.path.name, "type": "csv", "row": row_no}
                if self.id_column:
                    metadata["id"] = row[self.id_column]
                yield Document(page_content=content, metadata=metadata)


class _TextExtractor(HTMLParser):
    """Collects visible text from HTML, skipping <script> and <style>."""

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self._skip += 1
        self._in_title = tag == "title"

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self._skip:
            self._skip -= 1
        self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data.strip()
        elif not self._skip and data.strip():
            self.parts.append(data.strip())


class WebPageLoader(BaseLoader):
    """Download web pages and keep their visible text. Uses only the standard library."""

    def __init__(self, urls: list[str], timeout: float = 15.0):
        self.urls = urls
        self.timeout = timeout

    def lazy_load(self) -> Iterator[Document]:
        headers = {"User-Agent": os.getenv("USER_AGENT", "agentic-course/1.0")}
        for url in self.urls:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                html = response.read().decode(response.headers.get_content_charset() or "utf-8", errors="replace")
            parser = _TextExtractor()
            parser.feed(html)
            yield Document(
                page_content="\n".join(parser.parts),
                metadata={"source": url, "type": "web", "title": parser.title},
            )


class DirectoryLoader(BaseLoader):
    """Walk a folder and pick the right loader for each file by its extension."""

    LOADERS = {".md": TextFileLoader, ".txt": TextFileLoader, ".pdf": PdfLoader, ".csv": CsvRowLoader}

    def __init__(self, folder: str | Path, recursive: bool = True):
        self.folder = Path(folder)
        self.recursive = recursive

    def lazy_load(self) -> Iterator[Document]:
        pattern = "**/*" if self.recursive else "*"
        for path in sorted(self.folder.glob(pattern)):
            loader_class = self.LOADERS.get(path.suffix.lower())
            if path.is_file() and loader_class is not None:
                yield from loader_class(path).lazy_load()
