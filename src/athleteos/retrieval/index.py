"""Hybrid search index: dense (bge-small) + sparse (BM25) named vectors in Qdrant,
Reciprocal Rank Fusion, then a cross-encoder reranker with a relevance threshold.

Embeddings run on ONNX (fastembed) — no PyTorch, small image, fast cold start.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

from athleteos.config import Settings
from athleteos.data.ingest import AthleteRecord
from athleteos.log import get_logger

log = get_logger("retrieval")

DENSE = "dense"
SPARSE = "bm25"
_NAMESPACE = uuid.UUID("6f1c3e1e-6d8c-4f4e-9b7a-2b1f9d0c5a11")


@dataclass(frozen=True)
class Hit:
    id: str
    name: str
    kind: str
    text: str
    score: float  # reranker score (higher = more relevant)


def point_id(record_id: str) -> str:
    """Deterministic UUID so re-indexing overwrites instead of duplicating."""
    return str(uuid.uuid5(_NAMESPACE, record_id))


class HybridIndex:
    """Process-wide singleton: models and the Qdrant client are loaded once."""

    def __init__(self, settings: Settings):
        self.s = settings
        self._lock = threading.Lock()
        cache = str(settings.model_cache_dir)
        t = settings.onnx_threads
        self.dense = TextEmbedding(settings.dense_model, cache_dir=cache, threads=t)
        self.sparse = SparseTextEmbedding(settings.sparse_model, cache_dir=cache, threads=t)
        self.reranker = TextCrossEncoder(settings.rerank_model, cache_dir=cache, threads=t)
        if settings.qdrant_url:
            self.client = QdrantClient(url=settings.qdrant_url)
        else:
            settings.qdrant_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(settings.qdrant_path))

    # ------------------------------------------------------------ build

    @property
    def _meta_file(self) -> Path:
        return self.s.var_dir / "index_meta.json"

    def is_current(self, fingerprint: str) -> bool:
        if not self.client.collection_exists(self.s.collection):
            return False
        try:
            meta = json.loads(self._meta_file.read_text())
        except (OSError, ValueError):
            return False
        return meta == self._expected_meta(fingerprint)

    def _expected_meta(self, fingerprint: str) -> dict[str, str]:
        return {"fingerprint": fingerprint, "dense": self.s.dense_model, "sparse": self.s.sparse_model}

    def rebuild(self, records: list[AthleteRecord], fingerprint: str) -> int:
        """Drop and recreate the collection so stale points can never survive a re-index."""
        with self._lock:
            texts = [r.text for r in records]
            dense_vecs = list(self.dense.embed(texts, batch_size=64))
            sparse_vecs = list(self.sparse.embed(texts, batch_size=64))
            if self.client.collection_exists(self.s.collection):
                self.client.delete_collection(self.s.collection)
            self.client.create_collection(
                self.s.collection,
                vectors_config={DENSE: models.VectorParams(size=len(dense_vecs[0]), distance=models.Distance.COSINE)},
                sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
            points = [
                models.PointStruct(
                    id=point_id(r.id),
                    vector={
                        DENSE: d.tolist(),
                        SPARSE: models.SparseVector(indices=sp.indices.tolist(), values=sp.values.tolist()),
                    },
                    payload={"record_id": r.id, "name": r.name, "kind": r.kind, "text": r.text},
                )
                for r, d, sp in zip(records, dense_vecs, sparse_vecs, strict=True)
            ]
            for i in range(0, len(points), 128):
                self.client.upsert(self.s.collection, points=points[i : i + 128])
            self._meta_file.write_text(json.dumps(self._expected_meta(fingerprint)))
            log.info("index rebuilt", extra={"data": {"points": len(points)}})
            return len(points)

    def count(self) -> int:
        if not self.client.collection_exists(self.s.collection):
            return 0
        return self.client.count(self.s.collection).count

    # ------------------------------------------------------------ search

    def search(self, query: str, top_k: int | None = None, kind: str | None = None) -> list[Hit]:
        top_k = top_k or self.s.top_k
        dense_q = next(iter(self.dense.query_embed(query))).tolist()
        sp = next(iter(self.sparse.query_embed(query)))
        flt = (
            models.Filter(must=[models.FieldCondition(key="kind", match=models.MatchValue(value=kind))])
            if kind else None
        )
        with self._lock:
            res = self.client.query_points(
                self.s.collection,
                prefetch=[
                    models.Prefetch(query=dense_q, using=DENSE, limit=self.s.prefetch_k, filter=flt),
                    models.Prefetch(
                        query=models.SparseVector(indices=sp.indices.tolist(), values=sp.values.tolist()),
                        using=SPARSE, limit=self.s.prefetch_k, filter=flt,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=self.s.rerank_candidates,
                with_payload=True,
            ).points
        if not res:
            return []
        payloads: list[dict[str, Any]] = [p.payload or {} for p in res]
        scores = list(self.reranker.rerank(query, [p["text"] for p in payloads], batch_size=32))
        ranked = sorted(zip(scores, payloads, strict=True), key=lambda x: x[0], reverse=True)
        return [
            Hit(p["record_id"], p["name"], p["kind"], p["text"], float(s))
            for s, p in ranked[:top_k]
            if s > self.s.rerank_threshold
        ]

    def close(self) -> None:
        self.client.close()
