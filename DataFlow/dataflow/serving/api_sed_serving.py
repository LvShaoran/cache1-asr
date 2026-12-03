"""Multipart adapter for an existing ATST-F SED service; no model downloads/retries."""

import json
import math
import mimetypes
from numbers import Real
from pathlib import Path
from typing import Any, List, Optional
from urllib.parse import urlsplit

import requests

from dataflow import get_logger
from dataflow.core import LLMServingABC
from dataflow.utils.speech.sound_events import validate_labels, validate_options


class APISEDServing(LLMServingABC):
    """Detect sound events through the existing ATST-compatible HTTP protocol."""

    def __init__(
        self, api_url: str, connect_timeout: float = 10.0, read_timeout: float = 180.0
    ) -> None:
        """Configure an existing ATST-compatible event detection service.

        Args:
            api_url: Full /v1/audio/events endpoint; labels use /v1/labels.
            connect_timeout: Connection timeout in seconds.
            read_timeout: Response timeout in seconds.
        """
        parsed = urlsplit(api_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
            or not parsed.path.rstrip("/").endswith("/v1/audio/events")
        ):
            raise ValueError(
                "api_url must be the full HTTP(S) /v1/audio/events endpoint without credentials"
            )
        for value in (connect_timeout, read_timeout):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError("Timeouts must be positive finite numbers")
        self.api_url = api_url.rstrip("/")
        self.labels_url = self.api_url[: -len("/audio/events")] + "/labels"
        self.timeout = (connect_timeout, read_timeout)
        self.session = requests.Session()
        self.logger = get_logger()
        self._labels = None

    def start_serving(self) -> None:
        """Log the configured client; the remote service must already be running."""
        self.logger.info("APISEDServing: using an existing SED service.")

    def get_labels(self) -> List[str]:
        """Fetch and cache the service label vocabulary."""
        if self._labels is None:
            try:
                with self.session.get(
                    self.labels_url, timeout=self.timeout, allow_redirects=False
                ) as response:
                    body = self._json(response)
            except requests.RequestException:
                raise RuntimeError(
                    "SED label service connection error or timeout"
                ) from None
            if not isinstance(body, dict):
                raise RuntimeError("SED labels response must be an object")
            self._labels = validate_labels(body.get("labels"))
        return list(self._labels)

    def detect(
        self,
        audio_paths: List[str],
        threshold: float = 0.5,
        labels: Optional[List[str]] = None,
        min_duration_seconds: float = 0.0,
        merge_gap_seconds: float = 0.0,
    ) -> List[Optional[List[dict]]]:
        """Detect events, returning one event list or None per input file.

        Args:
            audio_paths: Local audio files, uploaded sequentially.
            threshold: Detection confidence threshold.
            labels: Optional subset of the service label vocabulary.
            min_duration_seconds: Minimum event duration sent to the service.
            merge_gap_seconds: Same-label merge gap sent to the service.

        Returns:
            Event lists in input order, with times in seconds relative to each
            input. Unreadable files and HTTP 400/413 yield None.

        Raises:
            ValueError: Detection settings or labels are invalid.
            RuntimeError: HTTP 422, transport/auth/server or protocol failure.
        """
        validate_options(threshold, labels, min_duration_seconds, merge_gap_seconds)
        if not audio_paths:
            return []
        known = set(self.get_labels())
        if labels is not None and not set(labels) <= known:
            raise ValueError("Unknown requested SED labels")
        data = dict(
            threshold=threshold,
            min_duration_seconds=min_duration_seconds,
            merge_gap_seconds=merge_gap_seconds,
        )
        if labels is not None:
            data["labels_json"] = json.dumps(list(labels), ensure_ascii=False)
        outputs = []
        for position, path in enumerate(audio_paths):
            try:
                if not isinstance(path, str) or not path.strip():
                    raise ValueError("Expected a local audio path")
                source = Path(path).expanduser().resolve()
                # Validate/open locally; network/protocol errors below deliberately propagate.
                stream = source.open("rb")
            except (ValueError, OSError) as exc:
                self.logger.warning(f"Cannot read SED input {position}: {exc}")
                outputs.append(None)
                continue
            try:
                with stream, self.session.post(
                    self.api_url,
                    files={
                        "file": (
                            source.name,
                            stream,
                            mimetypes.guess_type(source.name)[0]
                            or "application/octet-stream",
                        )
                    },
                    data=data,
                    timeout=self.timeout,
                    allow_redirects=False,
                ) as response:
                    if response.status_code in {400, 413}:
                        self.logger.warning(
                            f"SED input {position} rejected (HTTP {response.status_code})"
                        )
                        outputs.append(None)
                        continue
                    body = self._json(response)
            except requests.RequestException:
                raise RuntimeError("SED service connection error or timeout") from None
            if not isinstance(body, dict) or not isinstance(body.get("events"), list):
                raise RuntimeError("SED response must contain an events list")
            outputs.append(body["events"])
        return outputs

    def generate_from_input(
        self, user_inputs: List[str], system_prompt: str = ""
    ) -> List[str]:
        """Satisfy the serving interface; use the task-specific method instead."""
        raise NotImplementedError("Use APISEDServing.detect(audio_paths, ...).")

    @staticmethod
    def _json(response: requests.Response) -> Any:
        """Read a successful JSON response or raise a protocol error."""
        if not 200 <= response.status_code < 300:
            raise RuntimeError(f"SED service failed (HTTP {response.status_code})")
        try:
            return response.json()
        except ValueError:
            raise RuntimeError("SED service returned invalid JSON") from None

    def cleanup(self) -> None:
        """Close the HTTP session."""
        self.session.close()
