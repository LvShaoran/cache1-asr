"""TTS clients for OpenAI-compatible speech and Qwen CustomVoice Gradio APIs.

Both protocols return encoded audio in input order. Requests are sequential and
are never retried automatically. TTSGenerator owns writing audio to disk.
"""

import io
import json
import math
import os
import re
import time
import wave
from typing import Any, List, Optional
from urllib.parse import quote, urlsplit

import requests

from dataflow import get_logger
from dataflow.core import LLMServingABC


class APITTSServing(LLMServingABC):
    """Synthesize audio with an explicitly selected HTTP protocol."""

    def __init__(
        self,
        api_url: str = "https://api.openai.com/v1/audio/speech",
        key_name_of_api_key: Optional[str] = "DF_TTS_API_KEY",
        model_name: str = "gpt-4o-mini-tts",
        voice: str = "alloy",
        response_format: str = "wav",
        connect_timeout: float = 10.0,
        read_timeout: float = 120.0,
        speed: Optional[float] = None,
        instructions: Optional[str] = None,
        *,
        protocol: str = "openai",
        base_url: Optional[str] = None,
        language: str = "Auto",
    ) -> None:
        """Configure a client without sending a synthesis request.

        Args:
            api_url: Full speech endpoint for the openai protocol.
            key_name_of_api_key: Environment variable holding the API key.
                Set None for a Gradio service without authentication.
            model_name: Model sent to the openai endpoint. Gradio uses the
                model already loaded by its server and does not send this field.
            voice: Provider voice; maps to speaker for qwen_gradio (e.g. Vivian).
            response_format: wav, flac or mp3; qwen_gradio supports only wav.
            connect_timeout: Connection timeout in seconds.
            read_timeout: Response timeout in seconds; also bounds Gradio waits.
                Set 180 to match the former Qwen client default.
            speed: Optional openai speech speed from 0.25 to 4.0.
            instructions: Speaking instructions; None uses the service default.
            protocol: openai (default) or qwen_gradio (CustomVoice run_instruct).
            base_url: Gradio root URL, required only for qwen_gradio.
            language: Gradio language, such as Auto or Chinese.

        Raises:
            ValueError: Credentials or protocol-specific settings are invalid.
        """
        self.logger = get_logger()
        if protocol not in {"openai", "qwen_gradio"}:
            raise ValueError("protocol must be openai or qwen_gradio")
        self.protocol = protocol
        if protocol == "openai":
            if base_url is not None or language != "Auto":
                raise ValueError(
                    "base_url and language are only supported by qwen_gradio"
                )
            if key_name_of_api_key is None:
                raise ValueError("openai TTS requires key_name_of_api_key")
            api_key = os.environ.get(key_name_of_api_key)
            if (
                not api_key
                or not api_key.strip()
                or api_key == "REPLACE_WITH_YOUR_TTS_API_KEY"
            ):
                raise ValueError(
                    f"Set {key_name_of_api_key} to your TTS API key before running"
                )
            if response_format not in {"wav", "flac", "mp3"}:
                raise ValueError("response_format must be wav, flac, or mp3")
            if not api_url or not model_name or not voice:
                raise ValueError("api_url, model_name and voice must be nonempty")
            if connect_timeout <= 0 or read_timeout <= 0:
                raise ValueError("Timeouts must be positive")
            if speed is not None and (
                isinstance(speed, bool)
                or not isinstance(speed, (int, float))
                or not 0.25 <= speed <= 4.0
            ):
                raise ValueError("speed must be a number between 0.25 and 4.0")
        else:
            if api_url != "https://api.openai.com/v1/audio/speech":
                raise ValueError("Use base_url, not api_url, for qwen_gradio")
            if not isinstance(base_url, str) or not base_url.strip():
                raise ValueError("qwen_gradio requires base_url")
            parsed = urlsplit(base_url)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.netloc
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("base_url must be an HTTP(S) Gradio service URL")
            if not all(
                math.isfinite(t) and t > 0 for t in (connect_timeout, read_timeout)
            ):
                raise ValueError("Timeouts must be positive and finite")
            if not language or not voice:
                raise ValueError("language and voice must be nonempty")
            if speed is not None or response_format != "wav":
                raise ValueError(
                    "qwen_gradio supports only WAV and has no speed parameter"
                )
            self.base_url = base_url.rstrip("/")
            api_key = None
            if key_name_of_api_key is not None:
                api_key = os.environ.get(key_name_of_api_key, "").strip()
                if not api_key:
                    raise ValueError(f"Set {key_name_of_api_key} before running")
        if instructions is not None and (
            not isinstance(instructions, str) or not instructions.strip()
        ):
            raise ValueError("instructions must be a nonempty string or None")
        self.api_url = api_url
        self.model_name = model_name
        self.voice = voice
        self.response_format = response_format
        self.speed = speed
        self.instructions = instructions
        self.language = language
        self.timeout = (connect_timeout, read_timeout)
        self.session = requests.Session()
        if api_key:
            self.session.headers.update({"Authorization": f"Bearer {api_key.strip()}"})
        self.logger.info(f"Initializing {self.__class__.__name__}...")

    def start_serving(self) -> None:
        """Log readiness; the remote server must already be running."""
        self.logger.info("APITTSServing: using an existing TTS service.")

    def generate_from_input(
        self, user_inputs: List[str], system_prompt: str = ""
    ) -> List[dict]:
        """Return audio bytes and format for each text, preserving input order.

        Args:
            user_inputs: Nonempty texts to synthesize.
            system_prompt: Must be empty for openai. For qwen_gradio, a nonempty
                value overrides instructions, preserving its existing behavior.

        Returns:
            One {"audio": bytes, "format": str} dictionary per input.

        Raises:
            ValueError: Inputs or system_prompt are unsupported.
            RuntimeError: The service fails or returns malformed audio/results.
        """
        if self.protocol == "openai" and system_prompt:
            raise ValueError("APITTSServing currently requires an empty system_prompt")
        if not all(isinstance(text, str) and text.strip() for text in user_inputs):
            raise ValueError("TTS inputs must be nonempty strings")
        results = []
        self.logger.info(f"Synthesizing {len(user_inputs)} texts...")
        for position, text in enumerate(user_inputs):
            try:
                if self.protocol == "openai":
                    result = self._synthesize_openai(text, position)
                else:
                    result = self._synthesize_gradio(
                        text, system_prompt or self.instructions or ""
                    )
                results.append(result)
            except requests.RequestException:
                if self.protocol == "openai":
                    message = f"TTS request for input {position} failed due to a connection error or timeout"
                else:
                    message = f"Qwen TTS input {position} failed due to a connection error or timeout"
                raise RuntimeError(message) from None
            self.logger.info(f"Synthesized {position + 1}/{len(user_inputs)} texts")
        return results

    def _synthesize_openai(self, text: str, position: int) -> dict:
        """Send one speech request and validate the encoded audio response."""
        payload = {
            "model": self.model_name,
            "input": text,
            "voice": self.voice,
            "response_format": self.response_format,
        }
        if self.speed is not None:
            payload["speed"] = self.speed
        if self.instructions is not None:
            payload["instructions"] = self.instructions
        with self.session.post(
            self.api_url,
            json=payload,
            timeout=self.timeout,
            allow_redirects=False,
        ) as response:
            if not 200 <= response.status_code < 300:
                raise RuntimeError(
                    f"TTS request for input {position} failed (HTTP {response.status_code}); "
                    "check API URL, key permissions, billing and model access"
                )
            content_type = response.headers.get("Content-Type", "").lower()
            if "json" in content_type or content_type.startswith("text/"):
                raise RuntimeError(
                    f"TTS input {position} returned text instead of audio"
                )
            audio = response.content
            if not audio:
                raise RuntimeError(f"TTS input {position} returned empty audio")
            return {"audio": audio, "format": self.response_format}

    @staticmethod
    def _check_response(response: requests.Response, stage: str) -> None:
        """Reject failed Gradio stages without logging provider response bodies."""
        if not 200 <= response.status_code < 300:
            raise RuntimeError(f"Qwen TTS {stage} failed (HTTP {response.status_code})")

    def _wait_result(self, event_id: str) -> Any:
        """Read the Gradio completion event within the configured wait timeout."""
        deadline = time.monotonic() + self.timeout[1]
        url = f"{self.base_url}/gradio_api/call/run_instruct/{event_id}"
        with self.session.get(
            url, stream=True, timeout=self.timeout, allow_redirects=False
        ) as response:
            self._check_response(response, "result")
            response.encoding = "utf-8"
            event, data = "", []
            for line in response.iter_lines(chunk_size=1, decode_unicode=True):
                if time.monotonic() > deadline:
                    raise RuntimeError("Qwen TTS result exceeded the wait timeout")
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    data.append(line[5:].lstrip())
                elif not line:
                    if event == "error":
                        raise RuntimeError("Qwen TTS generation failed on the server")
                    if event == "complete":
                        try:
                            return json.loads("\n".join(data))
                        except ValueError:
                            raise RuntimeError(
                                "Qwen TTS returned invalid result JSON"
                            ) from None
                    event, data = "", []
        raise RuntimeError("Qwen TTS stream ended before a complete result")

    def _synthesize_gradio(self, text: str, instruction: str) -> dict:
        """Submit once, wait for completion and download a nonempty PCM WAV."""
        with self.session.post(
            f"{self.base_url}/gradio_api/call/run_instruct",
            json={"data": [text, self.language, self.voice, instruction]},
            timeout=self.timeout,
            allow_redirects=False,
        ) as response:
            self._check_response(response, "submission")
            try:
                result = response.json()
            except ValueError:
                raise RuntimeError(
                    "Qwen TTS returned invalid submission JSON"
                ) from None
        event_id = result.get("event_id") if isinstance(result, dict) else None
        if not isinstance(event_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]+", event_id
        ):
            raise RuntimeError("Qwen TTS did not return a valid event_id")
        result = self._wait_result(event_id)
        if (
            not isinstance(result, list)
            or not result
            or not isinstance(result[0], dict)
        ):
            raise RuntimeError("Qwen TTS did not return an audio file")
        path = result[0].get("path")
        if not isinstance(path, str) or not path:
            raise RuntimeError("Qwen TTS did not return an audio file path")
        # Download from the configured service; do not follow a returned external URL.
        url = f"{self.base_url}/gradio_api/file={quote(path, safe='/')}"
        with self.session.get(
            url, timeout=self.timeout, allow_redirects=False
        ) as response:
            self._check_response(response, "audio download")
            audio = response.content
        try:
            with wave.open(io.BytesIO(audio), "rb") as wav:
                if wav.getnframes() <= 0:
                    raise ValueError("empty audio")
        except (wave.Error, EOFError, ValueError):
            raise RuntimeError(
                "Qwen TTS returned invalid or empty PCM WAV audio"
            ) from None
        return {"audio": audio, "format": "wav"}

    def cleanup(self) -> None:
        """Close the HTTP session without stopping the remote service."""
        self.session.close()
