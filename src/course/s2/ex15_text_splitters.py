"""Session 2 - Example 15: chunking (splitting documents into pieces).

Run:  python -m course.s2.ex15_text_splitters
"""
from langchain_text_splitters import (
    CharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from course.core.config import DATA_DIR
from course.core.loaders import TextFileLoader

doc = TextFileLoader(DATA_DIR / "northwind" / "policies" / "returns.md").load()[0]
print(f"Original: {len(doc.page_content)} characters\n")

# 1) The naive way: cut on one separator only.
naive = CharacterTextSplitter(separator="\n\n", chunk_size=200, chunk_overlap=0)
print("CharacterTextSplitter ->", [len(c) for c in naive.split_text(doc.page_content)])

# 2) The recommended default: try paragraph breaks, then lines, then spaces, then characters.
recursive = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=40)
chunks = recursive.split_documents([doc])  # keeps (and copies) the metadata
print("Recursive (200/40)    ->", [len(c.page_content) for c in chunks])
print("\nFirst two chunks - notice the overlap:")
for c in chunks[:2]:
    print("   |", c.page_content.replace("\n", " ")[:200])

# 3) Splitting by Markdown headings keeps each section together and records the headings.
md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "title"), ("##", "section")])
sections = md_splitter.split_text(doc.page_content)
print(f"\nMarkdown header splitter -> {len(sections)} sections:")
for s in sections:
    print(f"   {s.metadata}  ({len(s.page_content)} chars)")

# 4) Size in TOKENS instead of characters (what the model actually counts).
#    (tiktoken downloads its vocabulary file the first time, so this needs internet once.)
try:
    token_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base", chunk_size=60, chunk_overlap=10
    )
    print("\nToken-based (60 tokens) ->", len(token_splitter.split_text(doc.page_content)), "chunks")
except Exception as err:  # e.g. no internet on first run
    print("\nToken-based splitting skipped:", type(err).__name__)
