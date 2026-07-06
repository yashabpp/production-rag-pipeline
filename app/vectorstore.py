"""Vector store abstraction. ChromaStore is the local-dev default; to move to
Pinecone/Qdrant, implement VectorStore with the same four methods and switch
the factory at the bottom — nothing else in the app touches Chroma directly."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.config import get_settings


@dataclass
class StoredChunk:
    id: str
    text: str
    metadata: dict
    score: float = 0.0  # similarity in [0, 1] when returned from query()


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, ids: list[str], texts: list[str], embeddings: list[list[float]],
               metadatas: list[dict]) -> None: ...

    @abstractmethod
    def query(self, embedding: list[float], k: int) -> list[StoredChunk]: ...

    @abstractmethod
    def get_all(self) -> list[StoredChunk]:
        """Full corpus dump — used to build the BM25 keyword index."""

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def reset(self) -> None: ...


class ChromaStore(VectorStore):
    def __init__(self, persist_dir: str | None = None, collection: str | None = None):
        import chromadb  # lazy: heavy import

        s = get_settings()
        self._client = chromadb.PersistentClient(path=persist_dir or s.chroma_dir)
        self._name = collection or s.collection_name
        self._col = self._client.get_or_create_collection(
            self._name, metadata={"hnsw:space": "cosine"}
        )

    def upsert(self, ids, texts, embeddings, metadatas):
        # Chroma caps batch sizes; stay well under the limit.
        batch = 512
        for i in range(0, len(ids), batch):
            self._col.upsert(
                ids=ids[i : i + batch],
                documents=texts[i : i + batch],
                embeddings=embeddings[i : i + batch],
                metadatas=metadatas[i : i + batch],
            )

    def query(self, embedding, k):
        res = self._col.query(
            query_embeddings=[embedding],
            n_results=min(k, max(self.count(), 1)),
            include=["documents", "metadatas", "distances"],
        )
        chunks = []
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            # cosine distance -> similarity in [0, 1]
            chunks.append(StoredChunk(id=cid, text=doc, metadata=meta or {}, score=1.0 - dist))
        return chunks

    def get_all(self):
        res = self._col.get(include=["documents", "metadatas"])
        return [
            StoredChunk(id=cid, text=doc, metadata=meta or {})
            for cid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"])
        ]

    def count(self):
        return self._col.count()

    def reset(self):
        self._client.delete_collection(self._name)
        self._col = self._client.get_or_create_collection(
            self._name, metadata={"hnsw:space": "cosine"}
        )


_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        _store = ChromaStore()
    return _store
