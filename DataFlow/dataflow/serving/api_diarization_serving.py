"""Multipart client for an already running pyannote diarization service."""

import math
import mimetypes
from numbers import Real
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlsplit

import requests

from dataflow import get_logger
from dataflow.core import LLMServingABC


class APIDiarizationServing(LLMServingABC):
    """Call the pyannote HTTP endpoint without downloading a model."""

    def __init__(
        self, api_url: str, connect_timeout: float = 10.0, read_timeout: float = 300.0
    ) -> None:
        """Configure an existing pyannote-compatible diarization service.

        Args:
            api_url: Full /v1/audio/diarize endpoint.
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
            or not parsed.path.rstrip("/").endswith("/v1/audio/diarize")
        ):
            raise ValueError(
                "api_url must be the full HTTP(S) /v1/audio/diarize endpoint"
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
        self.timeout = (connect_timeout, read_timeout)
        self.session = requests.Session()
        self.logger = get_logger()

    def start_serving(self) -> None:
        """Log the configured client; the remote service must already be running."""
        self.logger.info(
            "APIDiarizationServing: using an existing diarization service."
        )

    def diarize(
        self,
        audio_paths: List[str],
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
    ) -> List[Optional[List[dict]]]:
        """Return speaker intervals in input-file order.

        Args:
            audio_paths: Local audio files to upload.
            num_speakers: Exact count; mutually exclusive with min/max counts.
            min_speakers: Optional lower bound for estimated speaker count.
            max_speakers: Optional upper bound for estimated speaker count.

        Returns:
            Lists of speaker_id/start_seconds/end_seconds dictionaries, with
            times relative to each file. Unreadable files or HTTP 400/413 yield
            None; an empty list means no returned speaker intervals.

        Raises:
            ValueError: Speaker-count constraints conflict or are invalid.
            RuntimeError: A transport, HTTP or response-schema failure occurs.
        """
        self._validate_count(num_speakers, "num_speakers")
        self._validate_count(min_speakers, "min_speakers")
        self._validate_count(max_speakers, "max_speakers")
        if num_speakers is not None and (
            min_speakers is not None or max_speakers is not None
        ):
            raise ValueError("num_speakers cannot be combined with min/max_speakers")
        if (
            min_speakers is not None
            and max_speakers is not None
            and min_speakers > max_speakers
        ):
            raise ValueError("min_speakers cannot exceed max_speakers")
        outputs = []
        data = {
            key: str(value)
            for key, value in {
                "num_speakers": num_speakers,
                "min_speakers": min_speakers,
                "max_speakers": max_speakers,
            }.items()
            if value is not None
        }
        for position, path in enumerate(audio_paths):
            try:
                source = Path(path).expanduser().resolve()
                stream = source.open("rb")
            except (ValueError, OSError) as exc:
                self.logger.warning(f"Cannot read diarization input {position}: {exc}")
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
                            f"Diarization input {position} rejected (HTTP {response.status_code})"
                        )
                        outputs.append(None)
                        continue
                    if not 200 <= response.status_code < 300:
                        raise RuntimeError(
                            f"Diarization service failed (HTTP {response.status_code})"
                        )
                    try:
                        body = response.json()
                    except ValueError:
                        raise RuntimeError(
                            "Diarization service returned invalid JSON"
                        ) from None
            except requests.RequestException:
                raise RuntimeError(
                    "Diarization service connection error or timeout"
                ) from None
            if not isinstance(body, dict) or not isinstance(body.get("segments"), list):
                raise RuntimeError("Diarization response must contain a segments list")
            outputs.append(
                [
                    {
                        "speaker_id": item.get("speaker"),
                        "start_seconds": item.get("start"),
                        "end_seconds": item.get("end"),
                    }
                    if isinstance(item, dict)
                    else item
                    for item in body["segments"]
                ]
            )
        return outputs

    def generate_from_input(
        self, user_inputs: List[str], system_prompt: str = ""
    ) -> List[str]:
        """Satisfy the serving interface; use the task-specific method instead."""
        raise NotImplementedError(
            "Use APIDiarizationServing.diarize(audio_paths, ...)."
        )

    @staticmethod
    def _validate_count(value: Optional[int], name: str) -> Optional[int]:
        """Validate an optional speaker count."""
        if value is None:
            return
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer or None")
        return value

    def cleanup(self) -> None:
        """Close the HTTP session."""
        self.session.close()
