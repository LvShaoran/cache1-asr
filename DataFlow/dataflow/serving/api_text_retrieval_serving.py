"""HTTP embedding/reranking adapters; explicit endpoints, no model downloads/retries."""

import math
import os
from typing import List, Optional
from urllib.parse import urlsplit

import requests

from dataflow import get_logger
from dataflow.core import LLMServingABC
from dataflow.utils.retrieval.vectors import validate_vectors


class _JSONServing(LLMServingABC):
    """Share HTTP configuration and lifecycle between retrieval clients."""

    def __init__(
        self,
        api_url: str,
        model_name: str,
        key_name_of_api_key: Optional[str] = None,
        read_timeout: float = 120.0,
    ) -> None:
        """Configure a JSON retrieval endpoint and optional authentication.

        Args:
            api_url: Full HTTP(S) endpoint without embedded credentials/query.
            model_name: Model identifier sent to the service.
            key_name_of_api_key: Optional API-key environment variable.
            read_timeout: Response timeout in seconds; connect timeout is 10.
        """
        self.logger = get_logger()
        parsed = urlsplit(api_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "Provide a full HTTP(S) endpoint without embedded credentials/query"
            )
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name is required")
        if not math.isfinite(read_timeout) or read_timeout <= 0:
            raise ValueError("read_timeout must be positive and finite")
        self.api_url, self.model_name = api_url, model_name
        self.timeout = (10.0, read_timeout)
        self.session = requests.Session()
        if key_name_of_api_key:
            key = os.environ.get(key_name_of_api_key, "").strip()
            if not key:
                raise ValueError(f"Set {key_name_of_api_key}")
            self.session.headers["Authorization"] = f"Bearer {key}"

    def start_serving(self) -> None:
        """Log readiness without starting a remote service or sending requests."""
        self.logger.info(
            f"{self.__class__.__name__}: using an existing retrieval service."
        )

    def _post(self, payload: dict) -> dict:
        """POST once and validate the JSON response object; errors propagate."""
        try:
            with self.session.post(
                self.api_url, json=payload, timeout=self.timeout, allow_redirects=False
            ) as response:
                if not 200 <= response.status_code < 300:
                    raise RuntimeError(
                        f"Text retrieval service failed (HTTP {response.status_code})"
                    )
                try:
                    body = response.json()
                except ValueError:
                    raise RuntimeError(
                        "Text retrieval service returned invalid JSON"
                    ) from None
        except requests.RequestException:
            raise RuntimeError(
                "Text retrieval service connection error or timeout"
            ) from None
        if not isinstance(body, dict):
            raise RuntimeError("Text retrieval response must be an object")
        return body

    def cleanup(self) -> None:
        """Close the HTTP session."""
        self.session.close()


class APIEmbeddingServing(_JSONServing):
    """POST {model, input:[text]} -> {data:[{index, embedding}]} (float encoding)."""

    def __init__(
        self,
        api_url: str,
        model_name: str,
        key_name_of_api_key: Optional[str] = None,
        read_timeout: float = 120.0,
        input_type: Optional[str] = None,
        instruction: Optional[str] = None,
    ) -> None:
        """Configure an embedding endpoint with optional role extensions.

        Args:
            api_url: Full embeddings endpoint.
            model_name: Embedding model identifier.
            key_name_of_api_key: Optional API-key environment variable.
            read_timeout: Response timeout in seconds.
            input_type: query/document or None; only sent when configured.
            instruction: Optional embedding instruction for compatible servers.
        """
        if input_type not in {None, "query", "document"}:
            raise ValueError("input_type must be query, document or None")
        if instruction is not None and (
            not isinstance(instruction, str) or not instruction.strip()
        ):
            raise ValueError("instruction must be nonempty text or None")
        super().__init__(api_url, model_name, key_name_of_api_key, read_timeout)
        self.input_type, self.instruction = input_type, instruction

    def generate_embedding_from_input(
        self, texts: List[str], batch_size: int = 32
    ) -> List[List[float]]:
        """Embed nonempty texts in batches and restore original input order.

        Args:
            texts: Input texts.
            batch_size: Maximum number of texts per request.

        Returns:
            Finite, nonzero, dimension-consistent vectors in input order.

        Raises:
            ValueError: Inputs or batch size are invalid.
            RuntimeError: Transport, HTTP, response indices or vectors are invalid.
        """
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size < 1
        ):
            raise ValueError("batch_size must be positive")
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Embedding inputs must be nonempty text")
        output = []
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset : offset + batch_size]
            payload = dict(model=self.model_name, input=batch, encoding_format="float")
            if self.input_type is not None:
                payload["input_type"] = self.input_type
            if self.instruction is not None:
                payload["instruction"] = self.instruction
            body = self._post(payload)
            items = body.get("data")
            if not isinstance(items, list) or len(items) != len(batch):
                raise RuntimeError("Embedding response count mismatch")
            by_index = {}
            for item in items:
                index = item.get("index") if isinstance(item, dict) else None
                if (
                    isinstance(index, bool)
                    or not isinstance(index, int)
                    or not 0 <= index < len(batch)
                    or index in by_index
                ):
                    raise RuntimeError("Invalid/duplicate embedding index")
                by_index[index] = item.get("embedding")
            vectors = [by_index[i] for i in range(len(batch))]
            validate_vectors(vectors, len(batch))
            output.extend(vectors)
        if output:
            validate_vectors(output, len(texts))
        return output

    def generate_from_input(
        self, user_inputs: List[str], system_prompt: str = ""
    ) -> List[str]:
        """Satisfy the serving interface; use the task-specific method instead."""
        raise NotImplementedError(
            "Use APIEmbeddingServing.generate_embedding_from_input(texts, ...)."
        )


class APIRerankServing(_JSONServing):
    """POST {model,query,documents,top_n} -> {results:[{index,relevance_score}]}.

    Returns scores in input-document order, not server ranking order.
    """

    def rerank(self, query: str, documents: List[str]) -> List[float]:
        """Score every candidate, returning scores in input-document order.

        Args:
            query: User question or search text.
            documents: Candidate texts; an empty list sends no request.

        Returns:
            One finite relevance score per document, not sorted by rank.

        Raises:
            RuntimeError: Transport, HTTP, indices or returned scores are invalid.
        """
        if not documents:
            return []
        body = self._post(
            dict(
                model=self.model_name,
                query=query,
                documents=documents,
                top_n=len(documents),
            )
        )
        results = body.get("results")
        if not isinstance(results, list) or len(results) != len(documents):
            raise RuntimeError("Rerank response must score every candidate")
        scores = {}
        for item in results:
            index = item.get("index") if isinstance(item, dict) else None
            score = item.get("relevance_score") if isinstance(item, dict) else None
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or not 0 <= index < len(documents)
                or index in scores
                or isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
            ):
                raise RuntimeError("Invalid rerank index/score")
            scores[index] = float(score)
        return [scores[i] for i in range(len(documents))]

    def generate_from_input(
        self, user_inputs: List[str], system_prompt: str = ""
    ) -> List[str]:
        """Satisfy the serving interface; use the task-specific method instead."""
        raise NotImplementedError("Use APIRerankServing.rerank(query, documents).")
