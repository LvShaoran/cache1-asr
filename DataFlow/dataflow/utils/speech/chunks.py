"""Build retrieval text chunks from aligned windows, without audio/model calls."""

import hashlib
import json
import math
from numbers import Integral, Real
import re
import unicodedata

import pandas as pd

from dataflow import get_logger


class TranscriptChunker:
    def __init__(self, max_chars: int = 200):
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
            raise ValueError("max_chars must be a positive integer")
        self.max_chars = max_chars
        self.logger = get_logger()


    @staticmethod
    def _normalized(text):
        chars, positions = [], []
        for index, char in enumerate(text):
            if not char.isspace() and not unicodedata.category(char).startswith("P"):
                folded = char.casefold()
                chars.extend(folded)
                positions.extend([index] * len(folded))
        return "".join(chars), positions

    @staticmethod
    def _identifier(value):
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, Integral) and not isinstance(value, bool):
            return int(value)
        raise ValueError("Source/window IDs must be nonempty strings or integers")

    @staticmethod
    def _finite(value):
        return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)

    def _units(self, text, alignment, duration):
        if not isinstance(alignment, (list, tuple)) or not alignment:
            raise ValueError("Missing alignment")
        normalized, positions = self._normalized(text)
        cursor, previous_end, units = 0, 0.0, []
        for item in alignment:
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                raise ValueError("Invalid alignment text unit")
            unit_text, _ = self._normalized(item["text"])
            if not unit_text or normalized[cursor:cursor + len(unit_text)] != unit_text:
                raise ValueError("Alignment text does not match transcript")
            start, end = item.get("start_seconds"), item.get("end_seconds")
            if not all(self._finite(v) for v in (start, end)):
                raise ValueError("Nonfinite alignment times")
            # JSON/sample arithmetic can differ by sub-microsecond rounding only.
            if not 0 <= start <= end <= duration + 1e-6 or start < previous_end:
                raise ValueError("Unordered, overlapping or out-of-window alignment")
            first, last = positions[cursor], positions[cursor + len(unit_text) - 1] + 1
            if units and first < units[-1][1]:
                raise ValueError("An alignment boundary splits a case-folded character")
            units.append([first, last, min(float(start), duration), min(float(end), duration)])
            cursor += len(unit_text)
            previous_end = end
        if cursor != len(normalized):
            raise ValueError("Alignment does not cover the full transcript")
        # Attach punctuation and inter-unit whitespace to the preceding unit,
        # except an opening quote/bracket, which belongs to the following unit.
        boundaries = [0]
        for left, right in zip(units, units[1:]):
            boundary = right[0]
            for pos in range(left[1], right[0]):
                if text[pos] in '“‘「『（([{':
                    boundary = pos
                    break
            boundaries.append(boundary)
        boundaries.append(len(text))
        return [(boundaries[i], boundaries[i + 1], u[2], u[3]) for i, u in enumerate(units)]

    def _pack(self, text, units):
        # Decimal points do not end sentences. Abbreviations remain heuristic.
        sentence_ends = {m.end() for m in re.finditer(r"[。！？!?…\n]|(?<!\d)\.|\.(?!\d)", text)}
        sentences, current = [], []
        for unit in units:
            current.append(unit)
            if any(unit[0] < boundary <= unit[1] for boundary in sentence_ends):
                sentences.append(current)
                current = []
        if current:
            sentences.append(current)

        groups = []
        for sentence in sentences:
            part = []
            for unit in sentence:
                if part and len(text[part[0][0]:unit[1]].strip()) > self.max_chars:
                    groups.append(part)
                    part = []
                part.append(unit)
            if part:
                groups.append(part)
        chunks, current = [], []
        for group in groups:
            if current and len(text[current[0][0]:group[-1][1]].strip()) > self.max_chars:
                chunks.append(current)
                current = []
            current.extend(group)
        if current:
            chunks.append(current)
        return [(c[0][0], c[-1][1], c[0][2], c[-1][3], "alignment") for c in chunks]

    def process(
        self, dataframe, text_key: str = "transcript", alignment_key: str = "alignment",
        source_id_key: str = "source_audio_id", window_id_key: str = "window_id",
        window_start_key: str = "window_start_seconds", window_end_key: str = "window_end_seconds",
        output_key: str = "chunk_text", chunk_id_key: str = "chunk_id",
        start_key: str = "chunk_start_seconds", end_key: str = "chunk_end_seconds",
        timestamp_level_key: str = "timestamp_level", parent_window_key: str = "parent_window",
    ):
        inputs = [text_key, alignment_key, source_id_key, window_id_key, window_start_key, window_end_key]
        outputs = [output_key, chunk_id_key, start_key, end_key, timestamp_level_key, parent_window_key]
        keys = inputs + outputs
        if any(not isinstance(k, str) or not k.strip() for k in keys) or len(set(keys)) != len(keys):
            raise ValueError("Input/output column names must be nonempty and distinct")
        self.text_key, self.output_key = text_key, output_key
        frame = dataframe.copy()
        for key in inputs:
            if key not in frame.columns:
                if not frame.empty:
                    raise KeyError(key)
                frame[key] = []
        for key in outputs:
            if key in frame.columns:
                raise ValueError(f"Output column already exists: {key}")
        records = []
        for position in range(len(frame)):
            row = frame.iloc[position].to_dict()
            try:
                text = row[text_key]
                if not isinstance(text, str) or not self._normalized(text)[0]:
                    raise ValueError("Empty or punctuation-only transcript")
                source, window = self._identifier(row[source_id_key]), self._identifier(row[window_id_key])
                start, end = row[window_start_key], row[window_end_key]
                if not all(self._finite(v) for v in (start, end)) or not 0 <= start < end:
                    raise ValueError("Invalid source recording window bounds")
                start, end = float(start), float(end)
            except (ValueError, TypeError) as exc:
                self.logger.warning(f"Skipping transcript row {position}: {exc}")
                continue
            try:
                chunks = self._pack(text, self._units(text, row[alignment_key], end - start))
            except (ValueError, TypeError) as exc:
                self.logger.warning(f"Using window timestamps for row {position}: {exc}")
                chunks = [(0, len(text), 0.0, end - start, "window")]
            for first, last, local_start, local_end, level in chunks:
                chunk_text = text[first:last].strip()
                absolute_start, absolute_end = min(end, start + local_start), min(end, start + local_end)
                identity = ["transcript_chunk_v1", source, window, first, last, chunk_text,
                            absolute_start, absolute_end, level]
                chunk_id = "sha256:" + hashlib.sha256(json.dumps(
                    identity, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
                ).encode("utf-8")).hexdigest()
                records.append({source_id_key: source, window_id_key: window,
                                window_start_key: start, window_end_key: end,
                                output_key: chunk_text, chunk_id_key: chunk_id,
                                start_key: absolute_start, end_key: absolute_end,
                                timestamp_level_key: level, parent_window_key: row.copy()})
        columns = [source_id_key, window_id_key, window_start_key, window_end_key, *outputs]
        return pd.DataFrame(records, columns=columns)
