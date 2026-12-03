"""Exact cosine index with stable ordering and metadata-preserving JSON storage."""

import json
from pathlib import Path

import numpy as np

from dataflow.utils.retrieval.vectors import validate_vectors


def validate_document(document):
    """Check common document fields; task metadata remains opaque to the index."""
    if not isinstance(document, dict):
        raise TypeError("Index document must be an object")
    for key in ("document_id", "text"):
        if not isinstance(document.get(key), str) or not document[key].strip():
            raise ValueError(f"Document requires {key}")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish only complete JSON, in the same user-selected directory.
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    partial.replace(path)


class VectorIndex:
    """Normalized dense vectors plus arbitrary document metadata."""

    def __init__(self, documents, vectors, embedding_id):
        if not isinstance(embedding_id, str) or not embedding_id.strip():
            raise ValueError(
                "embedding_id is required to prevent mixing embedding models"
            )
        for document in documents:
            validate_document(document)
        if len({d["document_id"] for d in documents}) != len(documents):
            raise ValueError("Duplicate document IDs")
        self.documents, self.embedding_id = documents, embedding_id
        if not documents:
            if len(vectors):
                raise ValueError("Empty index cannot contain vectors")
            self.vectors = np.empty((0, 0))
        else:
            array = validate_vectors(vectors, len(documents))
            norms = np.linalg.norm(array, axis=1, keepdims=True)
            if not np.isfinite(norms).all():
                raise ValueError("Vector norms overflow")
            self.vectors = array / norms

    def save(self, path):
        write_json(
            path,
            {
                "schema_version": 1,
                "embedding_id": self.embedding_id,
                "documents": self.documents,
                "vectors": self.vectors.tolist(),
            },
        )

    @classmethod
    def load(cls, path, embedding_id):
        body = json.loads(Path(path).read_text(encoding="utf-8"))
        if body.get("schema_version") != 1 or body.get("embedding_id") != embedding_id:
            raise ValueError("Index version or embedding model identity mismatch")
        return cls(body["documents"], body["vectors"], embedding_id)

    def search(self, vector, top_k, kinds=None, min_similarity=None):
        if not self.documents:
            return []
        query = validate_vectors([vector], 1)[0]
        if query.shape[0] != self.vectors.shape[1]:
            raise ValueError("Query embedding dimension differs from index")
        query = query / np.linalg.norm(query)
        scores = self.vectors @ query
        order = sorted(
            range(len(scores)),
            key=lambda i: (-float(scores[i]), self.documents[i]["document_id"]),
        )
        return [
            dict(self.documents[i], retrieval_score=float(scores[i]))
            for i in order
            if (kinds is None or self.documents[i].get("kind") in kinds)
            and (min_similarity is None or scores[i] >= min_similarity)
        ][:top_k]
