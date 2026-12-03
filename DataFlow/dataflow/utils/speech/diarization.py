"""Annotate complete recordings with anonymous, possibly overlapping speakers."""

import math
from numbers import Integral, Real
from pathlib import Path
from typing import Optional, Protocol

import pandas as pd

from dataflow import get_logger


class DiarizationServingProtocol(Protocol):
    """Diarization service contract.

    ``diarize`` returns one segment list (or ``None`` for an individual
    failure) per input path. Service/protocol failures affecting the whole
    request must raise instead.
    """

    def diarize(self, audio_paths, num_speakers=None, min_speakers=None,
                max_speakers=None) -> list[Optional[list]]:
        ...


def _speaker_count(value, name):
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer or None")
    return int(value)


class DiarizationProcessor:
    def __init__(self, serving: DiarizationServingProtocol, num_speakers: int = None,
                 min_speakers: int = None, max_speakers: int = None,
                 batch_size: int = 1,
                 boundary_tolerance_seconds: float = 0.25):
        if not callable(getattr(serving, "diarize", None)):
            raise TypeError("serving must implement diarize(audio_paths, ...)")
        self.num_speakers = _speaker_count(num_speakers, "num_speakers")
        self.min_speakers = _speaker_count(min_speakers, "min_speakers")
        self.max_speakers = _speaker_count(max_speakers, "max_speakers")
        if self.num_speakers is not None and (
                self.min_speakers is not None or self.max_speakers is not None):
            raise ValueError("num_speakers cannot be combined with min/max_speakers")
        if (self.min_speakers is not None and self.max_speakers is not None
                and self.min_speakers > self.max_speakers):
            raise ValueError("min_speakers cannot exceed max_speakers")
        if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.boundary_tolerance_seconds = self._validate_tolerance(boundary_tolerance_seconds)
        self.serving = serving
        self.batch_size = int(batch_size)
        self.logger = get_logger()

    @staticmethod
    def _validate_tolerance(boundary_tolerance_seconds):
        if (isinstance(boundary_tolerance_seconds, bool)
                or not isinstance(boundary_tolerance_seconds, Real)
                or not math.isfinite(boundary_tolerance_seconds)
                or boundary_tolerance_seconds < 0):
            raise ValueError("boundary_tolerance_seconds must be a finite nonnegative number")
        return float(boundary_tolerance_seconds)

    @classmethod
    def _sanitize_segments(cls, items, duration, boundary_tolerance_seconds=0.25):
        """Validate intervals while tolerating tiny endpoint quantization errors.

        Returns ``(segments, diagnostics)``. A segment whose endpoint is only
        slightly outside the recording is clipped. A segment with a larger
        boundary error or malformed interval is dropped so one bad model frame
        cannot invalidate every other speaker interval. If a nonempty response
        contains no usable intervals, the caller treats the row as invalid.
        """
        tolerance = cls._validate_tolerance(boundary_tolerance_seconds)
        if not isinstance(items, list):
            raise ValueError("Missing speaker segment list")
        if (isinstance(duration, bool) or not isinstance(duration, Real)
                or not math.isfinite(duration) or duration <= 0):
            raise ValueError("Audio duration must be a positive finite number")
        duration = float(duration)
        checked = []
        diagnostics = {"clipped_count": 0, "dropped_count": 0, "dropped_reasons": {}}

        def drop(reason):
            diagnostics["dropped_count"] += 1
            diagnostics["dropped_reasons"][reason] = diagnostics["dropped_reasons"].get(reason, 0) + 1

        for item in items:
            if (not isinstance(item, dict)
                    or not isinstance(item.get("speaker_id"), str)
                    or not item["speaker_id"].strip()):
                drop("invalid_speaker_id")
                continue
            start, end = item.get("start_seconds"), item.get("end_seconds")
            if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
                   for v in (start, end)):
                drop("nonfinite_time")
                continue
            start, end = float(start), float(end)
            if start >= end:
                drop("empty_or_reversed")
                continue
            clipped_endpoints = 0
            if start < 0:
                if -start <= tolerance:
                    start = 0.0
                    clipped_endpoints += 1
                else:
                    drop("start_outside_tolerance")
                    continue
            if end > duration:
                if end - duration <= tolerance:
                    end = duration
                    clipped_endpoints += 1
                else:
                    drop("end_outside_tolerance")
                    continue
            if end <= 0 or start >= duration or start >= end:
                drop("outside_recording")
                continue
            diagnostics["clipped_count"] += clipped_endpoints
            checked.append((start, end, item["speaker_id"].strip()))

        if items and not checked:
            raise ValueError(f"No valid speaker intervals after tolerance filtering: {diagnostics}")

        # Service labels are often arbitrary (e.g. A/B). Remap by first
        # appearance so output is deterministic and anonymous within a file.
        names = {}
        result = []
        for start, end, source_id in sorted(checked, key=lambda x: (x[0], x[1], x[2])):
            if source_id not in names:
                names[source_id] = f"speaker_{len(names)}"
            result.append({"speaker_id": names[source_id], "start_seconds": start,
                           "end_seconds": end})
        return result, diagnostics

    @classmethod
    def _validate_segments(cls, items, duration, boundary_tolerance_seconds=0.25):
        result, _ = cls._sanitize_segments(items, duration, boundary_tolerance_seconds)
        return result

    def process(self, frame, audio_key, output_key):
        import soundfile as sf

        if (not isinstance(audio_key, str) or not audio_key.strip()
                or not isinstance(output_key, str) or not output_key.strip()
                or audio_key == output_key):
            raise ValueError("Input/output columns must be distinct nonempty strings")
        frame = frame.copy()
        if output_key in frame.columns:
            raise ValueError(f"Output column already exists: {output_key}")
        if audio_key not in frame.columns:
            if not frame.empty:
                raise KeyError(audio_key)
            frame[audio_key] = []

        outputs = [None] * len(frame)
        pending = []
        for position, audio in enumerate(frame[audio_key].tolist()):
            try:
                if not isinstance(audio, str) or not audio.strip():
                    raise ValueError("Expected a local audio path")
                path = Path(audio).expanduser().resolve()
                info = sf.info(str(path))
                if info.frames <= 0 or info.samplerate <= 0:
                    raise ValueError("Empty audio")
                pending.append((position, str(path), info.frames / info.samplerate))
            except (ValueError, TypeError, OSError, RuntimeError) as exc:
                self.logger.warning(f"Cannot diarize row {position}: {exc}")

        options = dict(num_speakers=self.num_speakers, min_speakers=self.min_speakers,
                       max_speakers=self.max_speakers)
        for offset in range(0, len(pending), self.batch_size):
            batch = pending[offset:offset + self.batch_size]
            paths = [item[1] for item in batch]
            # Deliberately allow global service errors to propagate before any
            # dataframe write, so a partial run cannot look complete.
            results = self.serving.diarize(paths, **options)
            if not isinstance(results, (list, tuple)) or len(results) != len(batch):
                raise RuntimeError("Diarization response count does not match input count")
            for (position, _, duration), items in zip(batch, results):
                try:
                    outputs[position], diagnostics = self._sanitize_segments(
                        items, duration, self.boundary_tolerance_seconds)
                    if diagnostics["clipped_count"] or diagnostics["dropped_count"]:
                        self.logger.warning(
                            "Diarization row %d: clipped %d interval endpoints; dropped %d intervals (%s)",
                            position, diagnostics["clipped_count"], diagnostics["dropped_count"],
                            diagnostics["dropped_reasons"],
                        )
                except (ValueError, TypeError) as exc:
                    self.logger.warning(f"Invalid diarization for row {position}: {exc}")

        frame[output_key] = pd.array(outputs, dtype=object)
        return frame

