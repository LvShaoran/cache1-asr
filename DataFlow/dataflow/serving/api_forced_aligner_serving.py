"""Qwen3-ForcedAligner JSON HTTP adapter for /v1/align.

Uploads local audio as a data URI, never as a path on the client machine.
No automatic retries. Invalid samples yield None; infrastructure/protocol
failures raise so callers do not silently persist an entirely failed batch.
"""

import base64
import math
import mimetypes
import os
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlsplit

import requests

from dataflow import get_logger
from dataflow.core import LLMServingABC


class APIForcedAlignerServing(LLMServingABC):
    LANGUAGES = {
        "zh": "Chinese",
        "en": "English",
        "yue": "Cantonese",
        "fr": "French",
        "de": "German",
        "it": "Italian",
        "ja": "Japanese",
        "ko": "Korean",
        "pt": "Portuguese",
        "ru": "Russian",
        "es": "Spanish",
    }

    def __init__(
        self,
        api_url: str,
        key_name_of_api_key: Optional[str] = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 120.0,
    ) -> None:
        """Configure a Qwen-compatible forced-alignment JSON endpoint.

        Args:
            api_url: Full alignment endpoint, normally /v1/align.
            key_name_of_api_key: Optional API-key environment variable.
            connect_timeout: Connection timeout in seconds.
            read_timeout: Response timeout in seconds.
        """
        parsed = urlsplit(api_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("api_url must be a full HTTP(S) alignment endpoint")
        if not all(math.isfinite(t) and t > 0 for t in (connect_timeout, read_timeout)):
            raise ValueError("Timeouts must be positive and finite")
        key = None
        if key_name_of_api_key is not None:
            key = os.environ.get(key_name_of_api_key, "").strip()
            if not key:
                raise ValueError(f"Set {key_name_of_api_key} before running")
        self.logger = get_logger()
        self.api_url = api_url
        self.timeout = (connect_timeout, read_timeout)
        self.session = requests.Session()
        if key:
            self.session.headers.update({"Authorization": f"Bearer {key}"})

    def start_serving(self) -> None:
        """Log the configured client; the remote service must already be running."""
        self.logger.info(
            "APIForcedAlignerServing: using an existing alignment service."
        )

    @classmethod
    def normalize_language(cls, language: str) -> str:
        """Map supported language codes/names to the service language name."""
        if not isinstance(language, str) or not language.strip():
            raise ValueError("Qwen ForcedAligner requires an explicit language")
        aliases = {name.lower(): name for name in cls.LANGUAGES.values()}
        aliases.update(cls.LANGUAGES)
        normalized = aliases.get(language.strip().lower())
        if normalized is None:
            raise ValueError("Unsupported Qwen ForcedAligner language")
        return normalized

    def align(
        self, audio_paths: List[str], texts: List[str], languages: List[str]
    ) -> List[Optional[List[dict]]]:
        """Align each transcript to its audio, preserving input order.

        Args:
            audio_paths: Local files uploaded as base64 data URIs.
            texts: Matching transcripts; no new transcription is generated.
            languages: Matching language codes or names.

        Returns:
            Lists of text/start_seconds/end_seconds dictionaries. Times are
            relative to each input file. Invalid samples/spans and HTTP 400/422
            yield None.

        Raises:
            ValueError: Input batch lengths differ.
            RuntimeError: Other HTTP errors, transport failures or malformed
                JSON/response schemas. Requests are not retried.
        """
        if not len(audio_paths) == len(texts) == len(languages):
            raise ValueError("Alignment audio/text/language batch sizes must match")
        results = []
        for position, (path, text, language) in enumerate(
            zip(audio_paths, texts, languages)
        ):
            try:
                language = self.normalize_language(language)
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("Alignment text must be nonempty")
                if not isinstance(path, str) or not path.strip():
                    raise ValueError("Alignment audio must be a local file path")
                source = Path(path).expanduser().resolve()
                audio = source.read_bytes()
                if not audio:
                    raise ValueError("Empty audio file")
            except (ValueError, OSError) as exc:
                self.logger.warning(f"Skipping alignment input {position}: {exc}")
                results.append(None)
                continue
            mime = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
            payload = {
                "audio": f"data:{mime};base64,"
                + base64.b64encode(audio).decode("ascii"),
                "text": text,
                "language": language,
            }
            try:
                with self.session.post(
                    self.api_url,
                    json=payload,
                    timeout=self.timeout,
                    allow_redirects=False,
                ) as response:
                    if response.status_code in {400, 422}:
                        self.logger.warning(
                            f"Alignment input {position} rejected (HTTP {response.status_code})"
                        )
                        results.append(None)
                        continue
                    if not 200 <= response.status_code < 300:
                        raise RuntimeError(
                            f"Alignment service failed (HTTP {response.status_code})"
                        )
                    try:
                        result = response.json()
                    except ValueError:
                        raise RuntimeError(
                            "Alignment service returned invalid JSON"
                        ) from None
            except requests.RequestException:
                raise RuntimeError(
                    "Alignment service connection error or timeout"
                ) from None
            if not isinstance(result, dict) or not isinstance(
                result.get("items"), list
            ):
                raise RuntimeError(
                    "Alignment service response must contain an items list"
                )
            items = result["items"]
            if not items or any(
                not isinstance(item, dict)
                or not {"text", "start_time", "end_time"}.issubset(item)
                for item in items
            ):
                self.logger.warning(f"Invalid alignment spans for input {position}")
                results.append(None)
                continue
            results.append(
                [
                    {
                        "text": item["text"],
                        "start_seconds": item["start_time"],
                        "end_seconds": item["end_time"],
                    }
                    for item in items
                ]
            )
            self.logger.info(f"Aligned {position + 1}/{len(audio_paths)} audio files")
        return results

    def generate_from_input(
        self, user_inputs: List[str], system_prompt: str = ""
    ) -> List[str]:
        """Satisfy the serving interface; use the task-specific method instead."""
        raise NotImplementedError(
            "Use APIForcedAlignerServing.align(audio_paths, texts, languages)."
        )

    def cleanup(self) -> None:
        """Close the HTTP session."""
        self.session.close()
