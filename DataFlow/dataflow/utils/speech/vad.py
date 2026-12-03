# Shared VAD defaults: minimum speech=250 ms, minimum silence=300 ms,
# RMS threshold=0.01, WebRTC aggressiveness=2, frame length=30 ms,
# Silero threshold=0.5, FFmpeg silence threshold=-35 dB.
# Padding is 100 ms for segmentation, 0 ms for activity evaluation.
# Energy/silence backends (RMS/FFmpeg) may count noise or music as speech.

import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import List, Tuple

import numpy as np


class VoiceActivityDetector:
    """Shared sample-index intervals; ends are exclusive and never overlap.

    Call prepare() before processing rows. Missing dependencies/model-loading
    failures are configuration errors, not evidence of absent speech.
    Short internal pauses may remain inside merged speech intervals.
    """

    _BACKENDS = {"silero", "webrtc", "rms", "ffmpeg"}

    def __init__(self, backend: str = "silero", speech_pad_ms: int = 0):
        if backend not in self._BACKENDS:
            raise ValueError(f"backend must be one of {sorted(self._BACKENDS)}")
        self.backend = backend
        self.min_speech_duration_ms = 250
        self.min_silence_duration_ms = 300
        self.speech_pad_ms = speech_pad_ms
        self.rms_threshold = 0.01
        self.webrtc_aggressiveness = 2
        self._silero_model = None
        self.ffmpeg_path = None

    def prepare(self):
        # Missing dependencies are configuration errors; do not discard the dataset.
        if self.backend == "silero":
            from silero_vad import load_silero_vad
            if self._silero_model is None:
                self._silero_model = load_silero_vad()
        elif self.backend == "webrtc":
            import webrtcvad
        elif self.backend == "ffmpeg":
            self.ffmpeg_path = shutil.which("ffmpeg")
            if self.ffmpeg_path is None:
                raise FileNotFoundError("FFmpeg is required on PATH")

    @staticmethod
    def read_wav(path: str) -> Tuple[int, bytes]:
        if not isinstance(path, str) or not path.strip():
            raise ValueError("Expected a nonempty local WAV path")
        with wave.open(str(Path(path).expanduser().resolve()), "rb") as wav_file:
            if wav_file.getnchannels() != 1 or wav_file.getsampwidth() != 2 or wav_file.getframerate() != 16000:
                raise ValueError("input must be 16 kHz mono PCM 16-bit WAV")
            pcm = wav_file.readframes(wav_file.getnframes())
            if not pcm or len(pcm) != wav_file.getnframes() * 2:
                raise ValueError("Empty or truncated WAV")
            return wav_file.getframerate(), pcm

    def _rms_segments(self, pcm: bytes, sample_rate: int) -> List[Tuple[int, int]]:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        frame_size = max(1, int(sample_rate * 0.03))
        active = []
        for start in range(0, len(samples), frame_size):
            frame = samples[start:start + frame_size]
            active.append(float(np.sqrt(np.mean(frame * frame))) >= self.rms_threshold)
        return self._frames_to_segments(active, frame_size, len(samples), sample_rate)

    def _webrtc_segments(self, pcm: bytes, sample_rate: int) -> List[Tuple[int, int]]:
        try:
            import webrtcvad
        except ImportError as exc:
            raise ImportError("backend='webrtc' requires the webrtcvad package") from exc
        frame_size = int(sample_rate * 0.03)
        vad = webrtcvad.Vad(self.webrtc_aggressiveness)
        active = [
            vad.is_speech(pcm[start * 2:start * 2 + frame_size * 2].ljust(frame_size * 2, b"\0"), sample_rate)
            for start in range(0, len(pcm) // 2, frame_size)
        ]
        return self._frames_to_segments(active, frame_size, len(pcm) // 2, sample_rate)

    def _silero_segments(self, pcm: bytes, sample_rate: int) -> List[Tuple[int, int]]:
        try:
            from silero_vad import get_speech_timestamps, load_silero_vad
            import torch
        except ImportError as exc:
            raise ImportError("backend='silero' requires silero-vad and torch") from exc
        if self._silero_model is None:
            self._silero_model = load_silero_vad()
        audio = torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0)
        timestamps = get_speech_timestamps(
            audio,
            self._silero_model,
            sampling_rate=sample_rate,
            min_speech_duration_ms=0,
            min_silence_duration_ms=self.min_silence_duration_ms,
            speech_pad_ms=0,
        )
        return [(int(item["start"]), int(item["end"])) for item in timestamps]

    def _ffmpeg_segments(self, path: str, duration_samples: int, sample_rate: int) -> List[Tuple[int, int]]:
        result = subprocess.run(
            [self.ffmpeg_path, "-nostdin", "-hide_banner", "-i", path, "-af",
             f"silencedetect=n=-35dB:d={self.min_silence_duration_ms / 1000}",
             "-f", "null", "-"],
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or "FFmpeg silence detection failed")
        intervals, cursor, in_silence = [], 0, False
        for event, value in re.findall(r"silence_(start|end): ([0-9.eE+-]+)", result.stderr):
            point = max(0, min(duration_samples, round(float(value) * sample_rate)))
            if event == "start":
                if point > cursor:
                    intervals.append((cursor, point))
                in_silence = True
            else:
                cursor = max(cursor, point)
                in_silence = False
        if not in_silence and cursor < duration_samples:
            intervals.append((cursor, duration_samples))
        return intervals

    @staticmethod
    def _frames_to_segments(active: List[bool], frame_size: int, total_samples: int, sample_rate: int):
        raw = []
        start = None
        for index, is_active in enumerate(active):
            if is_active and start is None:
                start = index * frame_size
            elif not is_active and start is not None:
                raw.append((start, min(index * frame_size, total_samples)))
                start = None
        if start is not None:
            raw.append((start, total_samples))
        return raw

    def detect(self, path: str, pcm: bytes, sample_rate: int) -> List[Tuple[int, int]]:
        if self.backend == "silero":
            raw = self._silero_segments(pcm, sample_rate)
        elif self.backend == "webrtc":
            raw = self._webrtc_segments(pcm, sample_rate)
        elif self.backend == "rms":
            raw = self._rms_segments(pcm, sample_rate)
        else:
            raw = self._ffmpeg_segments(path, len(pcm) // 2, sample_rate)
        # Merge short pauses before minimum-duration filtering, then pad.
        merged = []
        gap = round(sample_rate * self.min_silence_duration_ms / 1000)
        for start, end in sorted(raw):
            start, end = max(0, start), min(len(pcm) // 2, end)
            if end <= start:
                continue
            if merged and (start <= merged[-1][1] or start - merged[-1][1] < gap):
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        minimum = round(sample_rate * self.min_speech_duration_ms / 1000)
        padding = round(sample_rate * self.speech_pad_ms / 1000)
        result = []
        for start, end in merged:
            if end - start < minimum:
                continue
            start, end = max(0, start - padding), min(len(pcm) // 2, end + padding)
            if result and start <= result[-1][1]:
                result[-1] = (result[-1][0], max(end, result[-1][1]))
            else:
                result.append((start, end))
        return result
