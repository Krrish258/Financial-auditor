"""
build_vectorstore.py - Ingests all PDFs and indexes them into ChromaDB.

Run this once before starting the agent. Subsequent runs detect the
existing persisted store and skip re-embedding (fast reload).

Usage:
    source venv/bin/activate
    python build_vectorstore.py            # build or load
    python build_vectorstore.py --rebuild  # force wipe and re-index
"""

import sys
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

from src.ingestion.pdf_loader import PDFIngestionPipeline
from src.vectorstore.chroma_store import FinancialVectorStore

PDF_DIR    = os.getenv("PDF_DIR", "./data/pdfs")
CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")


def main(force_rebuild: bool = False):
    print("\n=== Financial Auditor — Vector Store Builder ===\n")

    # ── Step 1: Ingest PDFs ───────────────────────────────────────────────────
    pdf_dir = Path(PDF_DIR)
    pdfs = list(pdf_dir.glob("*.pdf"))
    if not pdfs:
        print(f"[ERROR] No PDFs found in {PDF_DIR}")
        print("        Run: python generate_synthetic_10k.py")
        sys.exit(1)

    print(f"[1/2] Ingesting {len(pdfs)} PDF(s) from {PDF_DIR}...")
    pipeline = PDFIngestionPipeline(chunk_size=1000, chunk_overlap=150)
    documents = pipeline.load_directory(PDF_DIR)
    print(f"      Total chunks produced: {len(documents)}\n")

    # ── Step 2: Build / Load ChromaDB ─────────────────────────────────────────
    chroma_path = Path(CHROMA_DIR) / "chroma.sqlite3"
    store = FinancialVectorStore(persist_dir=CHROMA_DIR)

    if force_rebuild or not chroma_path.exists():
        print(f"[2/2] Building ChromaDB index (this embeds all chunks)...")
        store.build(documents, force_rebuild=force_rebuild)
    else:
        print(f"[2/2] Existing index found — loading from disk...")
        store.load()

    # ── Summary ───────────────────────────────────────────────────────────────
    sources = store.get_all_sources()
    print(f"\n{'='*50}")
    print(f"Vector store ready.")
    print(f"  Companies indexed : {len(sources)}")
    for s in sources:
        print(f"    - {s}")
    print(f"  Total chunks      : {store._store._collection.count()}")
    print(f"  Persist path      : {Path(CHROMA_DIR).resolve()}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    force = "--rebuild" in sys.argv
    main(force_rebuild=force)
