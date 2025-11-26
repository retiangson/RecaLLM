from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class VectorStore:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.index_path: Path = settings.faiss_index_path
        self.docs_path: Path = settings.documents_path

        self._index = None
        self._docs: List[dict] = []

        self._load_index()
        self._load_docs()

    def _load_index(self) -> None:
        if self.index_path.exists():
            logger.info("Loading FAISS index from %s", self.index_path)
            self._index = faiss.read_index(str(self.index_path))
        else:
            logger.info("Creating new FAISS index (dim=%d)", self.dim)
            self._index = faiss.IndexFlatL2(self.dim)

    def _save_index(self) -> None:
        faiss.write_index(self._index, str(self.index_path))

    def _load_docs(self) -> None:
        self._docs = []
        if self.docs_path.exists():
            with self.docs_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    self._docs.append(json.loads(line))

    def _append_doc(self, doc: dict) -> int:
        doc_id = len(self._docs)
        doc["id"] = doc_id
        self._docs.append(doc)
        with self.docs_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
        return doc_id

    def add(self, embedding: np.ndarray, doc: dict) -> int:
        if embedding.ndim == 1:
            embedding = embedding.reshape(1, -1)
        assert embedding.shape[1] == self.dim
        doc_id = self._append_doc(doc)
        self._index.add(embedding)
        self._save_index()
        return doc_id

    def search(self, query_vec: np.ndarray, top_k: int) -> List[Tuple[dict, float]]:
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)
        assert query_vec.shape[1] == self.dim

        if self._index.ntotal == 0:
            return []

        scores, ids = self._index.search(query_vec, top_k)
        results: List[Tuple[dict, float]] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0 or idx >= len(self._docs):
                continue
            doc = self._docs[idx]
            results.append((doc, float(score)))
        return results
