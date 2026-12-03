"""Transcription API serving for local audio files.

Uses multipart audio uploads, JSON transcripts, and no automatic retries.
Model, endpoint, language and credentials belong to the serving configuration.
"""

import math
import mimetypes
import os
import re
from copy import copy
from pathlib import Path
from typing import List, Optional

import requests

from dataflow import get_logger
from dataflow.core import LLMServingABC


class APIASRServing(LLMServingABC):
    """Implement LLMServingABC using an audio/transcriptions compatible API."""

    def __init__(
        self,
        api_url: str = "https://api.openai.com/v1/audio/transcriptions",
        key_name_of_api_key: Optional[str] = "DF_ASR_API_KEY",
        model_name: str = "gpt-4o-mini-transcribe",
        language: Optional[str] = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 120.0,
        repetition_penalty: Optional[float] = None,
        response_protocol: str = "plain",
        supports_repetition_penalty: Optional[bool] = None,
    ) -> None:
        """Configure the transcription endpoint without sending requests.

        Args:
            api_url: Full multipart transcription endpoint.
            key_name_of_api_key: API-key environment variable; None disables auth.
            model_name: Model identifier sent to the service.
            language: Optional language hint (e.g. zh or en).
            connect_timeout: Connection timeout in seconds.
            read_timeout: Response timeout in seconds.
            repetition_penalty: Optional decoder penalty for compatible services.
            response_protocol: plain preserves text; qwen strips the ASR prefix.
            supports_repetition_penalty: Override protocol-based penalty support.

        Raises:
            ValueError: Required credentials or configuration are invalid.
        """
        self.logger = get_logger()
        # Explicit None supports trusted self-hosted endpoints without authentication.
        api_key = os.environ.get(key_name_of_api_key) if key_name_of_api_key else None
        if key_name_of_api_key is not None and (
            not api_key
            or not api_key.strip()
            or api_key == "REPLACE_WITH_YOUR_ASR_API_KEY"
        ):
            raise ValueError(
                f"Set {key_name_of_api_key} to your ASR API key before running"
            )
        if not api_url or not model_name:
            raise ValueError("api_url and model_name must be nonempty")
        if connect_timeout <= 0 or read_timeout <= 0:
            raise ValueError("Timeouts must be positive")
        self.api_url = api_url
        self.model_name = model_name
        self.language = language
        if response_protocol not in {"plain", "qwen"}:
            raise ValueError("response_protocol must be plain or qwen")
        if repetition_penalty is not None and (
            isinstance(repetition_penalty, bool)
            or not isinstance(repetition_penalty, (int, float))
            or not math.isfinite(repetition_penalty)
            or repetition_penalty <= 0
        ):
            raise ValueError("repetition_penalty must be finite and positive")
        if supports_repetition_penalty is not None and not isinstance(
            supports_repetition_penalty, bool
        ):
            raise ValueError("supports_repetition_penalty must be boolean or None")
        self.supports_repetition_penalty = (
            response_protocol == "qwen"
            if supports_repetition_penalty is None
            else supports_repetition_penalty
        )
        self.repetition_penalty = repetition_penalty
        self.response_protocol = response_protocol
        self.timeout = (connect_timeout, read_timeout)
        self.session = requests.Session()
        if api_key:
            self.session.headers.update({"Authorization": f"Bearer {api_key.strip()}"})
        self.logger.info(f"Initializing {self.__class__.__name__}...")

    def start_serving(self) -> None:
        """Log readiness; the remote server must already be running."""
        self.logger.info("APIASRServing: no local service to start.")

    def for_retry(self, repetition_penalty: float = 1.1) -> "APIASRServing":
        """Reuse the HTTP session with retry options; caller owns cleanup."""
        retry = copy(self)
        retry.repetition_penalty = (
            repetition_penalty if self.supports_repetition_penalty else None
        )
        return retry

    def generate_from_input(
        self, user_inputs: List[str], system_prompt: str = ""
    ) -> List[str]:
        """Transcribe local files in order with one request per file.

        Args:
            user_inputs: Local audio file paths.
            system_prompt: Optional prompt passed in the transcription prompt field.

        Returns:
            Transcripts in input order, including empty strings.

        Raises:
            ValueError: An input is not a nonempty path string.
            FileNotFoundError: An audio file does not exist.
            RuntimeError: A transport, HTTP or response-schema error occurs.
        """
        paths = []
        for position, source in enumerate(user_inputs):
            if not isinstance(source, str) or not source.strip():
                raise ValueError(f"ASR input {position} must be a local audio path")
            path = Path(source).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"ASR input {position} does not exist: {path}")
            paths.append(path)
        transcripts = []
        self.logger.info(f"Transcribing {len(paths)} audio files...")
        for position, path in enumerate(paths):
            data = {"model": self.model_name, "response_format": "json"}
            data.update(self._generation_fields())
            if self.language:
                data["language"] = self.language
            if system_prompt:
                # This endpoint has a prompt field rather than a chat system role.
                data["prompt"] = system_prompt
            mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            try:
                with path.open("rb") as audio:
                    with self.session.post(
                        self.api_url,
                        data=data,
                        files={"file": (path.name, audio, mime_type)},
                        timeout=self.timeout,
                        allow_redirects=False,
                    ) as response:
                        if not 200 <= response.status_code < 300:
                            raise RuntimeError(
                                f"ASR input {position} failed (HTTP {response.status_code}); "
                                "check endpoint, permissions, model and supported audio size/format"
                            )
                        try:
                            result = response.json()
                        except ValueError:
                            raise RuntimeError(
                                f"ASR input {position} returned invalid JSON"
                            ) from None
                        if not isinstance(result, dict) or not isinstance(
                            result.get("text"), str
                        ):
                            raise RuntimeError(
                                f"ASR input {position} did not return a text field"
                            )
                        transcripts.append(self._parse_transcript(result["text"]))
            except requests.RequestException:
                # Do not log provider response bodies or credentials.
                raise RuntimeError(
                    f"ASR input {position} failed due to a connection error or timeout"
                ) from None
            self.logger.info(f"Transcribed {position + 1}/{len(paths)} audio files")
        return transcripts

    def _parse_transcript(self, text: str) -> str:
        if self.response_protocol == "qwen":
            return re.sub(
                r"^\s*(?:language\s+[^<\r\n]+)?<asr_text>", "", text, count=1
            ).strip()
        return text

    def _generation_fields(self) -> dict:
        """Return decoder options supported by this endpoint."""
        return (
            {}
            if self.repetition_penalty is None or not self.supports_repetition_penalty
            else {"repetition_penalty": self.repetition_penalty}
        )

    def cleanup(self) -> None:
        """Close the HTTP session."""
        self.session.close()
