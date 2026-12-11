"""Plain unit tests: no model involved at all."""
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore

from course.core import ingest
from course.core.tools import calculate_shipping, get_order_status, search_products


def test_order_status_found_and_hides_email():
    text = get_order_status.invoke({"order_id": "nw-1002"})
    assert "shipped" in text
    assert "@" not in text  # we never leak customer emails to the model


def test_order_status_missing():
    assert "No order found" in get_order_status.invoke({"order_id": "NW-9999"})


def test_search_products_price_filter():
    text = search_products.invoke({"query": "tent", "max_price_usd": 300})
    assert "TN-400" in text and "TN-300" not in text


def test_shipping_rules():
    assert "free" in calculate_shipping.invoke({"order_total_usd": 80, "option": "standard"})
    assert "$14.95" in calculate_shipping.invoke({"order_total_usd": 50, "option": "express"})
    assert "free" in calculate_shipping.invoke({"order_total_usd": 50, "option": "express", "trail_club_member": True})


def test_loading_and_splitting():
    docs = ingest.load_documents()
    sources = {d.metadata["source"] for d in docs}
    assert {"returns.md", "faq.txt", "products.csv", "trail_guide.pdf"} <= sources
    chunks = ingest.split_documents(docs, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > len(docs)
    assert all(len(c.page_content) <= 300 for c in chunks)
    assert all("source" in c.metadata for c in chunks)


def test_vector_store_round_trip(tmp_path):
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=64))
    store.add_documents(ingest.split_documents(ingest.load_documents()))
    path = tmp_path / "index.json"
    store.dump(str(path))
    reloaded = InMemoryVectorStore.load(str(path), DeterministicFakeEmbedding(size=64))
    assert len(reloaded.similarity_search("returns", k=3)) == 3
