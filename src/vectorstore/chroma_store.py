"""
chroma_store.py - ChromaDB vector store with local sentence-transformer embeddings.

Design decisions relevant to the research paper:
- Embeddings: all-MiniLM-L6-v2 via sentence-transformers (local, no API key,
  384-dim vectors, strong semantic similarity for financial text)
- Persistence: ChromaDB writes to disk so chunks are embedded once and reused
  across agent sessions - critical for research reproducibility
- Metadata filtering: every retrieval can be scoped by company (source),
  section (Item 7, Item 8…), or content type (is_table=True/False)
  enabling the agent to do targeted multi-hop lookups
- Deduplication: documents are stored with deterministic IDs so re-running
  the build script does not create duplicate embeddings
"""

import os
from pathlib import Path
from typing import Optional

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()


# ── Embedding model ───────────────────────────────────────────────────────────
# all-MiniLM-L6-v2: 384-dim, ~80MB download on first use, then cached locally.
# Strong balance of speed and quality for financial document retrieval.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = "financial_10k"


def get_embeddings() -> HuggingFaceEmbeddings:
    """Initialise the local embedding model (downloaded once, then cached)."""
    print(f"[VectorStore] Loading embedding model: {EMBEDDING_MODEL}")
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ── Core Store Class ──────────────────────────────────────────────────────────

class FinancialVectorStore:
    """
    Wraps ChromaDB with financial-document-aware retrieval methods.

    The store supports three retrieval modes used by the agent:
      1. semantic_search   - pure vector similarity (broad context)
      2. table_search      - scoped to table chunks only (for number lookups)
      3. company_search    - scoped to a single company's filing
    """

    def __init__(self, persist_dir: str = CHROMA_PERSIST_DIR):
        self.persist_dir = persist_dir
        self.embeddings = get_embeddings()
        self._store: Optional[Chroma] = None

    # ── Build / Load ──────────────────────────────────────────────────────────

    def build(self, documents: list[Document], force_rebuild: bool = False) -> None:
        """
        Embed and index a list of LangChain Documents into ChromaDB.

        Uses deterministic document IDs (source + page + chunk_index + is_table)
        so re-running never creates duplicate embeddings.

        Parameters
        ----------
        documents    : output of PDFIngestionPipeline.load_directory()
        force_rebuild: wipe the existing collection before indexing
        """
        if force_rebuild:
            self._wipe()

        ids = [self._make_id(doc) for doc in documents]

        print(f"[VectorStore] Indexing {len(documents)} chunks into ChromaDB...")
        print(f"[VectorStore] Persist directory: {self.persist_dir}")

        self._store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            ids=ids,
            collection_name=COLLECTION_NAME,
            persist_directory=self.persist_dir,
        )
        print(f"[VectorStore] Done. Collection size: {self._store._collection.count()} chunks")

    def load(self) -> None:
        """Load an existing persisted ChromaDB collection from disk."""
        if not Path(self.persist_dir).exists():
            raise FileNotFoundError(
                f"No persisted store found at '{self.persist_dir}'. "
                "Run build() first."
            )
        print(f"[VectorStore] Loading persisted store from: {self.persist_dir}")
        self._store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=self.persist_dir,
        )
        print(f"[VectorStore] Loaded. Collection size: {self._store._collection.count()} chunks")

    def add_documents(self, documents: list[Document]) -> None:
        """Append new documents to an existing loaded store."""
        self._require_store()
        ids = [self._make_id(doc) for doc in documents]
        print(f"[VectorStore] Adding {len(documents)} chunks to existing ChromaDB...")
        self._store.add_documents(documents, ids=ids)
        print(f"[VectorStore] Done. New collection size: {self._store._collection.count()} chunks")

    def get_or_build(self, documents: list[Document]) -> None:
        """Load from disk if available, otherwise build from documents."""
        chroma_path = Path(self.persist_dir) / "chroma.sqlite3"
        if chroma_path.exists():
            self.load()
        else:
            self.build(documents)

    # ── Retrieval Methods ─────────────────────────────────────────────────────

    def semantic_search(
        self,
        query: str,
        k: int = 5,
        source: Optional[str] = None,
        section: Optional[str] = None,
    ) -> list[Document]:
        """
        Standard semantic similarity search across the full collection.

        Parameters
        ----------
        query   : natural language query
        k       : number of chunks to return
        source  : optional filter e.g. 'apple_10k_2023'
        section : optional filter e.g. 'Item 8: Financial Statements'
        """
        self._require_store()
        where = self._build_filter(source=source, section=section)
        return self._store.similarity_search(query, k=k, filter=where or None)

    def table_search(
        self,
        query: str,
        k: int = 5,
        source: Optional[str] = None,
        section: Optional[str] = None,
    ) -> list[Document]:
        """
        Retrieve financial numbers. 
        (We intentionally DO NOT filter by is_table=True anymore because real-world
        reports use invisible gridlines, causing structural tables to parse as text chunks).
        """
        self._require_store()
        where = self._build_filter(source=source, section=section)
        return self._store.similarity_search(query, k=k, filter=where)

    def company_search(
        self,
        query: str,
        company: str,
        k: int = 5,
        tables_only: bool = False,
    ) -> list[Document]:
        """
        Retrieve chunks scoped to a single company's 10-K filing.

        Parameters
        ----------
        company    : source name e.g. 'microsoft_10k_2023'
        tables_only: if True, restrict to table chunks only
        """
        self._require_store()
        where = self._build_filter(source=company, is_table=True if tables_only else None)
        return self._store.similarity_search(query, k=k, filter=where)

    def get_all_sources(self) -> list[str]:
        """Return unique company source names indexed in the store."""
        self._require_store()
        results = self._store._collection.get(include=["metadatas"])
        sources = {m["source"] for m in results["metadatas"] if "source" in m}
        return sorted(sources)

    def get_store(self) -> Chroma:
        """Return the raw Chroma instance (used by LangChain agent as retriever)."""
        self._require_store()
        return self._store

    def as_retriever(self, k: int = 5, **kwargs):
        """Return a LangChain-compatible retriever object for use in chains."""
        self._require_store()
        return self._store.as_retriever(search_kwargs={"k": k}, **kwargs)

    # ── Private Helpers ───────────────────────────────────────────────────────

    def _make_id(self, doc: Document) -> str:
        """Deterministic ID: source__page__chunk_index__table."""
        m = doc.metadata
        return (
            f"{m.get('source','unknown')}__"
            f"p{m.get('page', 0)}__"
            f"c{m.get('chunk_index', 0)}__"
            f"{'tbl' if m.get('is_table') else 'txt'}"
        )

    def _build_filter(
        self,
        source: Optional[str] = None,
        section: Optional[str] = None,
        is_table: Optional[bool] = None,
    ) -> dict:
        """
        Build a ChromaDB metadata filter dict.
        Multiple conditions are combined with $and.
        """
        conditions = []
        if source is not None:
            conditions.append({"source": {"$eq": source}})
        if section is not None:
            conditions.append({"section": {"$eq": section}})
        if is_table is not None:
            conditions.append({"is_table": {"$eq": is_table}})

        if not conditions:
            return {}
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def _require_store(self):
        if self._store is None:
            raise RuntimeError("Store not initialised. Call build() or load() first.")

    def _wipe(self):
        """Delete the persisted ChromaDB directory."""
        import shutil
        if Path(self.persist_dir).exists():
            shutil.rmtree(self.persist_dir)
            print(f"[VectorStore] Wiped existing store at: {self.persist_dir}")
