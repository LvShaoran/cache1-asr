"""Retrieve structured candidates from a local vector index; no answer LLM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dataflow import get_logger
from dataflow.core import LLMServingABC
from dataflow.utils.retrieval.index import VectorIndex
from dataflow.utils.retrieval.vectors import validate_vectors


class LocalVectorRetrievalServing(LLMServingABC):
    """Adapt local cosine search to RetrievalGenerator's asynchronous interface."""

    def __init__(
        self,
        input_index_path: str | Path,
        embedding_serving: LLMServingABC,
        embedding_id: str,
        candidate_k: int = 20,
    ) -> None:
        """Configure a local index and an existing query embedding service.

        Args:
            input_index_path: Existing JSON vector index path.
            embedding_serving: Service implementing generate_embedding_from_input.
            embedding_id: Expected model/deployment identity stored in the index.
            candidate_k: Maximum candidates per query, before reranking/selection.
        """
        if (
            isinstance(candidate_k, bool)
            or not isinstance(candidate_k, int)
            or candidate_k < 1
        ):
            raise ValueError("candidate_k must be a positive integer")
        if not callable(
            getattr(embedding_serving, "generate_embedding_from_input", None)
        ):
            raise TypeError("An embedding-capable service is required")
        self.logger = get_logger()
        self.logger.info(f"Initializing {self.__class__.__name__}...")
        self.index_path = input_index_path
        self.embedding_serving = embedding_serving
        self.embedding_id = embedding_id
        self.candidate_k = candidate_k
        self._index = None

    def load_index(self) -> VectorIndex:
        """Load once per serving instance, checking schema and embedding identity."""
        if self._index is None:
            self._index = VectorIndex.load(self.index_path, self.embedding_id)
        return self._index

    def start_serving(self) -> None:
        """Load the local index; does not start an HTTP server or a model."""
        self.load_index()

    async def generate_from_input(
        self, user_inputs: list[str], system_prompt: str = ""
    ) -> list[list[dict[str, Any]]]:
        """Return one candidate list per query, retaining all document metadata.

        system_prompt is accepted for the common serving interface; local search
        uses query text only. Empty indexes skip embedding requests.

        Args:
            user_inputs: Nonempty text queries, kept in input order.
            system_prompt: Accepted for interface compatibility; unused by search.

        Returns:
            One list of document dictionaries and retrieval scores per query.

        Raises:
            ValueError: A query or index identity is invalid.
            RuntimeError: Embedding generation or vector validation fails.
        """
        if not isinstance(user_inputs, (list, tuple)) or any(
            not isinstance(q, str) or not q.strip() for q in user_inputs
        ):
            raise ValueError("Queries must be a list of nonempty text")
        return self._retrieve(user_inputs)

    def _retrieve(self, questions: list[str]) -> list[list[dict[str, Any]]]:
        index = self.load_index()
        results = []
        for question in questions:
            if not index.documents:
                results.append([])
                continue
            # Preserve the previous one-query-per-request order and granularity.
            vectors = self.embedding_serving.generate_embedding_from_input([question])
            vector = validate_vectors(vectors, 1)[0]
            results.append(index.search(vector, self.candidate_k))
        return results

    def cleanup(self) -> None:
        """Release the cached index; the injected embedding service is caller-owned."""
        self._index = None
