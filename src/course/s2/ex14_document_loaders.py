"""Session 2 - Example 14: document loaders.

Run:  python -m course.s2.ex14_document_loaders
"""
from langchain_core.documents import Document

from course.core.config import DATA_DIR
from course.core.loaders import CsvRowLoader, DirectoryLoader, PdfLoader, TextFileLoader, WebPageLoader

kb = DATA_DIR / "northwind"

# 1) A Document is just text + a metadata dictionary.
doc = Document(page_content="Tents have a 2-year warranty.", metadata={"source": "handwritten"})
print("Document:", doc)

# 2) One loader per file type.
returns = TextFileLoader(kb / "policies" / "returns.md").load()
print(f"\nMarkdown: {len(returns)} doc, {len(returns[0].page_content)} characters, metadata={returns[0].metadata}")

pdf_pages = PdfLoader(kb / "trail_guide.pdf").load()
print(f"PDF     : {len(pdf_pages)} docs (one per page); page 2 starts: {pdf_pages[1].page_content[:60]!r}")

products = CsvRowLoader(kb / "products.csv", id_column="sku").load()
print(f"CSV     : {len(products)} docs (one per row); first:\n{products[0].page_content}\n")

# 3) lazy_load() yields documents one by one - memory friendly for huge folders.
print("Everything in the knowledge base:")
for d in DirectoryLoader(kb).lazy_load():
    extra = f"page {d.metadata['page']}" if "page" in d.metadata else (f"row {d.metadata['row']}" if "row" in d.metadata else "")
    print(f"  {d.metadata['source']:<18} {d.metadata['type']:<4} {extra:<8} {len(d.page_content):>5} chars")

# 4) Web pages (needs internet access).
try:
    web = WebPageLoader(["https://www.python.org/"]).load()
    print(f"\nWeb page title: {web[0].metadata['title']!r}, {len(web[0].page_content)} characters of text")
except OSError as err:
    print("\nWeb loading skipped:", err)
