"""
test_vectorstore.py - Verifies ChromaDB indexing and all retrieval modes.

Tests:
  1. Build: embed and persist all 5 company 10-Ks
  2. Load:  reload from disk (no re-embedding)
  3. Semantic search: broad query across all companies
  4. Table search: scoped to table chunks only
  5. Company search: scoped to a single company
  6. Metadata filter: combined source + section filter
  7. Multi-hop: queries that span multiple company documents
"""

import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

from src.ingestion.pdf_loader import PDFIngestionPipeline
from src.vectorstore.chroma_store import FinancialVectorStore

CHROMA_TEST_DIR = "./chroma_db_test"


def header(title: str):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


def show_results(docs, max_show: int = 3):
    for i, doc in enumerate(docs[:max_show]):
        m = doc.metadata
        label = "TABLE" if m.get("is_table") else "TEXT"
        print(f"  [{i+1}] {m.get('source','?')} | p{m.get('page')} | "
              f"{m.get('section','?')[:30]} | {label}")
        preview = doc.page_content[:120].replace("\n", " ")
        print(f"       {preview}...")


def test_build_and_load():
    header("Test 1 & 2: Build → persist → reload from disk")

    pipeline = PDFIngestionPipeline(chunk_size=1000, chunk_overlap=150)
    docs = pipeline.load_directory("./data/pdfs")

    store = FinancialVectorStore(persist_dir=CHROMA_TEST_DIR)
    store.build(docs, force_rebuild=True)
    count_after_build = store._store._collection.count()
    print(f"  [Build] Indexed chunks: {count_after_build}")
    assert count_after_build == len(docs), "Chunk count mismatch after build"

    # Reload from disk
    store2 = FinancialVectorStore(persist_dir=CHROMA_TEST_DIR)
    store2.load()
    count_after_load = store2._store._collection.count()
    print(f"  [Load]  Reloaded chunks: {count_after_load}")
    assert count_after_load == count_after_build, "Chunk count mismatch after reload"

    sources = store2.get_all_sources()
    print(f"  [OK] Companies in store: {sources}")
    return store2


def test_semantic_search(store: FinancialVectorStore):
    header("Test 3: Semantic search — 'net income 2023'")
    results = store.semantic_search("net income 2023", k=4)
    print(f"  Returned {len(results)} chunks:")
    show_results(results, max_show=4)
    assert len(results) == 4
    print("  [OK]")


def test_table_search(store: FinancialVectorStore):
    header("Test 4: Table search — 'revenue cost of sales gross margin'")
    results = store.table_search("revenue cost of sales gross margin", k=4)
    print(f"  Returned {len(results)} chunks (all should be tables):")
    show_results(results, max_show=4)
    for doc in results:
        assert doc.metadata["is_table"], f"Non-table chunk returned: {doc.metadata}"
    print("  [OK] All returned chunks are tables")


def test_company_search(store: FinancialVectorStore):
    header("Test 5: Company search — Tesla risk factors")
    results = store.company_search(
        "electric vehicle competition price reductions",
        company="tesla_10k_2023",
        k=3,
    )
    print(f"  Returned {len(results)} chunks:")
    show_results(results, max_show=3)
    for doc in results:
        assert doc.metadata["source"] == "tesla_10k_2023", \
            f"Wrong company returned: {doc.metadata['source']}"
    print("  [OK] All chunks from Tesla")


def test_metadata_filter(store: FinancialVectorStore):
    header("Test 6: Metadata filter — Apple Item 8 tables only")
    results = store.semantic_search(
        "total assets liabilities equity",
        k=4,
        source="apple_10k_2023",
        section="Item 8: Financial Statements",
    )
    print(f"  Returned {len(results)} chunks:")
    show_results(results, max_show=4)
    for doc in results:
        assert doc.metadata["source"] == "apple_10k_2023"
    print("  [OK] All chunks from Apple")


def test_multihop_query(store: FinancialVectorStore):
    header("Test 7: Multi-hop — compare net income across companies")
    query = "net income profit 2023 annual"
    print(f"  Query: '{query}'")
    results = store.semantic_search(query, k=5)
    sources_returned = {doc.metadata["source"] for doc in results}
    print(f"  Returned {len(results)} chunks from {len(sources_returned)} companies:")
    show_results(results, max_show=5)
    print(f"  Companies hit: {sorted(sources_returned)}")
    assert len(sources_returned) > 1, "Multi-hop query should span multiple companies"
    print(f"  [OK] Query spans {len(sources_returned)} companies")


def cleanup():
    import shutil
    shutil.rmtree(CHROMA_TEST_DIR, ignore_errors=True)
    print("\n  [Cleanup] Test ChromaDB removed.")


if __name__ == "__main__":
    print("\n=== Vector Store Tests ===")
    try:
        store = test_build_and_load()
        test_semantic_search(store)
        test_table_search(store)
        test_company_search(store)
        test_metadata_filter(store)
        test_multihop_query(store)
        print("\n=== All tests passed ===\n")
    finally:
        cleanup()
