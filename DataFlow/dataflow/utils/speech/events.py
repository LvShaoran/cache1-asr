"""Merge window-relative SED intervals into source-recording event rows."""

from collections import defaultdict
from decimal import Decimal
import hashlib
import json
import math
from numbers import Integral, Real

import pandas as pd

from dataflow import get_logger


class EventMerger:
    # JSON/dataframe round trips may introduce sub-nanosecond numeric noise.
    _TIME_EPSILON = Decimal("0.000000001")

    def __init__(self, merge_gap_seconds: float = 0.0):
        self._gap = self._number(merge_gap_seconds)
        if self._gap < 0:
            raise ValueError("merge_gap_seconds must be finite and nonnegative")
        self.merge_gap_seconds = float(merge_gap_seconds)
        self.logger = get_logger()


    @staticmethod
    def _number(value):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError("Expected a finite number, excluding booleans")
        # Decimal addition avoids artificial gaps such as 0.1 + 0.2 > 0.3.
        return Decimal(str(value))

    @staticmethod
    def _identifier(value):
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, Integral) and not isinstance(value, bool):
            return int(value)
        raise ValueError("Source/window IDs must be nonempty strings or integers")

    @staticmethod
    def _id_sort(value):
        return (type(value).__name__, str(value))

    def process(
        self, dataframe, input_key: str = "sound_events",
        source_id_key: str = "source_audio_id", window_id_key: str = "window_id",
        window_start_key: str = "window_start_seconds", window_end_key: str = "window_end_seconds",
        output_key: str = "event_label", event_id_key: str = "event_id",
        start_key: str = "event_start_seconds", end_key: str = "event_end_seconds",
        confidence_key: str = "max_confidence", sources_key: str = "event_sources",
    ):
        inputs = [input_key, source_id_key, window_id_key, window_start_key, window_end_key]
        outputs = [output_key, event_id_key, start_key, end_key, confidence_key, sources_key]
        keys = inputs + outputs
        if any(not isinstance(k, str) or not k.strip() for k in keys) or len(set(keys)) != len(keys):
            raise ValueError("Input/output column names must be nonempty and distinct")
        self.input_key, self.output_key = input_key, output_key
        frame = dataframe.copy()
        for key in inputs:
            if key not in frame.columns:
                if not frame.empty:
                    raise KeyError(key)
                frame[key] = []
        for key in outputs:
            if key in frame.columns:
                raise ValueError(f"Output column already exists: {key}")

        groups, window_bounds = defaultdict(list), {}
        for position in range(len(frame)):
            row = frame.iloc[position].to_dict()
            try:
                source, window = self._identifier(row[source_id_key]), self._identifier(row[window_id_key])
                window_start, window_end = self._number(row[window_start_key]), self._number(row[window_end_key])
                if not 0 <= window_start < window_end:
                    raise ValueError("Invalid source recording window bounds")
            except (ValueError, TypeError) as exc:
                self.logger.warning(f"Skipping SED window row {position}: {exc}")
                continue
            identity = (source, window)
            bounds = (window_start, window_end)
            if identity in window_bounds and window_bounds[identity] != bounds:
                raise ValueError(f"Conflicting window bounds for source/window ID: {identity}")
            window_bounds[identity] = bounds
            events = row[input_key]
            if events is None or (pd.api.types.is_scalar(events) and pd.isna(events)):
                self.logger.warning(f"Missing/failed SED result at row {position}; not treated as silence")
                continue
            if not isinstance(events, list):
                self.logger.warning(f"Skipping invalid SED list at row {position}")
                continue
            metadata = {key: value for key, value in row.items() if key not in inputs}
            for index, event in enumerate(events):
                try:
                    if not isinstance(event, dict) or not isinstance(event.get("label"), str) or not event["label"].strip():
                        raise ValueError("Expected a nonempty event label")
                    start, end, confidence = (self._number(event.get(k)) for k in
                                              ("start_seconds", "end_seconds", "confidence"))
                    duration = window_end - window_start
                    if not 0 <= start <= end <= duration + self._TIME_EPSILON or not 0 <= confidence <= 1:
                        raise ValueError("Event outside the window or invalid confidence")
                    start, end = min(start, duration), min(end, duration)
                except (ValueError, TypeError) as exc:
                    self.logger.warning(f"Skipping SED event {index} at row {position}: {exc}")
                    continue
                provenance = {
                    "window_id": window, "window_start_seconds": float(window_start),
                    "window_end_seconds": float(window_end), "event_index": index,
                    "event": event.copy(), "window_metadata": metadata.copy(),
                }
                groups[(source, event["label"])].append(
                    (window_start + start, window_start + end, float(confidence), provenance)
                )

        records = []
        for source, label in sorted(groups, key=lambda key: (self._id_sort(key[0]), key[1])):
            events = sorted(groups[(source, label)], key=lambda e: (
                e[0], e[1], self._id_sort(e[3]["window_id"]), e[3]["event_index"], e[2],
            ))
            merged = []
            for start, end, confidence, provenance in events:
                if merged and start <= merged[-1][1] + self._gap + self._TIME_EPSILON:
                    current = merged[-1]
                    current[1] = max(current[1], end)
                    current[2] = max(current[2], confidence)
                    current[3].append(provenance)
                else:
                    merged.append([start, end, confidence, [provenance]])
            for start, end, confidence, sources in merged:
                # Numeric output and identity use the same canonical float bounds.
                start, end = float(start) or 0.0, float(end) or 0.0
                identity = ["sound_event_v1", source, label, start, end]
                event_id = "sha256:" + hashlib.sha256(json.dumps(
                    identity, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
                ).encode("utf-8")).hexdigest()
                records.append({source_id_key: source, event_id_key: event_id, output_key: label,
                                start_key: start, end_key: end, confidence_key: confidence,
                                sources_key: sources})
        records.sort(key=lambda r: (self._id_sort(r[source_id_key]), r[start_key], r[end_key], r[output_key]))
        columns = [source_id_key, event_id_key, output_key, start_key, end_key, confidence_key, sources_key]
        return pd.DataFrame(records, columns=columns)

    @staticmethod
    def project_core_window(events, window, sample_rate=16000):
        """Project and clip evidence without merging or promoting confidence."""
        result = []
        for event in events:
            start = max(window['core_start_sample']/sample_rate,
                        window['input_start_sample']/sample_rate + event['start_seconds'])
            end = min(window['core_end_sample']/sample_rate,
                      window['input_start_sample']/sample_rate + event['end_seconds'])
            if end > start:
                result.append(dict(event, start_seconds=start, end_seconds=end,
                    confidence_scope='mean over original context-window event'))
        return result


def merge_record_events(result, merger):
    """Merge already-projected events once; no second window offset."""
    from dataflow.utils.speech.record_identity import recording_source_id
    norm = result['normalized_audio']
    rate = norm['normalization']['normalized_sample_rate']
    frame = pd.DataFrame([dict(source_audio_id=recording_source_id(result), window_id='recording',
        window_start_seconds=0., window_end_seconds=norm['normalization']['normalized_frames']/rate,
        normalized_audio_path=norm['path'], sound_events=result['annotations']['sed']['items'])])
    return merger.process(frame).to_dict('records')
