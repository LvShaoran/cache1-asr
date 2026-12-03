"""Add source/session coordinates to pipeline results without changing local times.

Only contiguous, duration-preserving crops and resampling are supported. Parent
links are caller-declared provenance, not proof that two files contain equal PCM.
"""
from copy import deepcopy
from fractions import Fraction
import math


VERSION = "speech-timeline-v1"
MODES = ("auto", "off", "all")


def validate_mode(mode):
    if mode not in MODES:
        raise ValueError("timeline_mode must be auto, off or all")
    return mode


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite seconds")
    return Fraction(str(value))


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _attach(item, key, value):
    # Recompute from unchanged local fields, never from a previously mapped time.
    if key in item and item[key] != value:
        raise ValueError(f"Conflicting existing {key}; preserve the original and check provenance")
    item[key] = value


class TimelineContext:
    """Validated coordinate transform for one normalized input file."""

    def __init__(self, source_record, normalized_audio):
        if not isinstance(source_record, dict) or not isinstance(normalized_audio, dict):
            raise ValueError("Expected pipeline source_record and normalized_audio objects")
        norm = normalized_audio.get("normalization")
        if not isinstance(norm, dict) or norm.get("schema_version") != "audio-normalization-v2":
            raise ValueError("Timeline mapping requires audio-normalization-v2 metadata")
        self.rate = _integer(norm.get("normalized_sample_rate"), "normalized_sample_rate", 1)
        self.frames = _integer(norm.get("normalized_frames"), "normalized_frames", 1)
        self.duration = Fraction(self.frames, self.rate)
        input_rate = _integer(norm.get("source_sample_rate"), "source_sample_rate", 1)
        path = _text(norm.get("source_path"), "source_path")
        if source_record.get("audio_path", path) != path:
            raise ValueError("Input path and normalization source_path disagree")
        mapping = source_record.get("source_mapping", {})
        if not isinstance(mapping, dict) or set(mapping) - {"parents", "session"}:
            raise ValueError("source_mapping accepts only parents and session")
        parents = mapping.get("parents", [])
        if not isinstance(parents, list):
            raise ValueError("source_mapping.parents must be an ordered list")
        self.parents = deepcopy(parents)
        self.links = []
        child_duration, child_rate = self.duration, self.rate
        seen = set()
        for parent in self.parents:
            if not isinstance(parent, dict) or set(parent) - {
                "source_id", "path", "sha256", "sample_rate", "frames",
                "start_sample", "end_sample", "channel_indices",
            }:
                raise ValueError("Unsupported source_mapping parent fields")
            identity = _text(parent.get("source_id"), "parent.source_id")
            if identity in seen:
                raise ValueError("Repeated parent source_id; crop lineage must not contain cycles")
            seen.add(identity)
            for key in ("path", "sha256"):
                if key in parent:
                    _text(parent[key], f"parent.{key}")
            rate = _integer(parent.get("sample_rate"), "parent.sample_rate", 1)
            frames = _integer(parent.get("frames"), "parent.frames", 1)
            start = _integer(parent.get("start_sample"), "parent.start_sample")
            end = _integer(parent.get("end_sample"), "parent.end_sample", 1)
            if not start < end <= frames:
                raise ValueError("Parent crop must satisfy 0 <= start < end <= frames")
            channels = parent.get("channel_indices")
            if channels is not None:
                if not isinstance(channels, list) or not channels:
                    raise ValueError("parent.channel_indices must be a nonempty list")
                for channel in channels:
                    _integer(channel, "parent.channel_indices")
                if len(set(channels)) != len(channels):
                    raise ValueError("Duplicate parent channel index")
            crop_duration = Fraction(end - start, rate)
            tolerance = Fraction(1, child_rate) + Fraction(1, rate)
            if abs(crop_duration - child_duration) > tolerance:
                raise ValueError("Parent crop duration differs from child duration; time stretching/concatenation is unsupported")
            self.links.append((Fraction(start, rate), crop_duration, tolerance))
            child_duration, child_rate = Fraction(frames, rate), rate
        if self.parents:
            root = self.parents[-1]
            self.source = {k: deepcopy(root[k]) for k in
                           ("source_id", "path", "sha256", "sample_rate", "frames") if k in root}
        else:
            self.source = dict(path=path, sha256=norm.get("source_sha256"),
                               sample_rate=input_rate, frames=None)
        session = mapping.get("session")
        if session is not None:
            if not isinstance(session, dict) or set(session) - {"session_id", "source_start_seconds"}:
                raise ValueError("session accepts session_id and source_start_seconds")
            _text(session.get("session_id"), "session.session_id")
            if source_record.get("session_id") not in (None, session["session_id"]):
                raise ValueError("session_id conflicts with source_mapping.session")
        self.session_id = session["session_id"] if session else source_record.get("session_id")
        self.session_offset = None
        if session and session.get("source_start_seconds") is not None:
            self.session_offset = _number(session["source_start_seconds"], "session.source_start_seconds")
        self.description = dict(
            version=VERSION, interval="half_open", mapping="duration_preserving_crops_and_resampling",
            provenance="caller_declared_parent_links; normalization_metadata",
            normalized_input=dict(path=normalized_audio.get("path"), sample_rate=self.rate, frames=self.frames),
            input_file=dict(path=path, sample_rate=input_rate,
                            channel_operation=norm.get("channel_operation"),
                            channel_indices=deepcopy(norm.get("channel_indices"))),
            source=self.source, source_basis="declared_root" if self.parents else "current_input_file",
            parents=self.parents, track_id=source_record.get("track_id"), session_id=self.session_id,
            session_source_start_seconds=float(self.session_offset) if self.session_offset is not None else None,
            session_status="mapped" if self.session_offset is not None else "unknown_offset",
            sample_rounding="nearest_ties_even; seconds retain sub-sample positions",
            end_policy="crop-boundary excess <= one child sample plus one parent sample is clamped and recorded",
        )

    def _source_time(self, local):
        adjustment = Fraction(0)
        for offset, duration, tolerance in self.links:
            if local > duration:
                if local - duration > tolerance:
                    raise ValueError("Mapped position exceeds declared parent crop")
                adjustment += duration - local
                local = duration
            local += offset
        return local, adjustment

    @staticmethod
    def _position(start, end, rate):
        return dict(start_seconds=float(start), end_seconds=float(end), sample_rate=rate,
                    start_sample=round(start * rate), end_sample=round(end * rate))

    def interval(self, start, end):
        if not 0 <= start <= end <= self.duration:
            raise ValueError("Interval exceeds the normalized input timeline")
        source_start, adjust_start = self._source_time(start)
        source_end, adjust_end = self._source_time(end)
        result = dict(normalized_input=self._position(start, end, self.rate),
                      source=self._position(source_start, source_end, self.source["sample_rate"]),
                      session=None)
        if adjust_start or adjust_end:
            result["source_boundary_adjustment_seconds"] = dict(start=float(adjust_start), end=float(adjust_end))
        if self.session_offset is not None:
            result["session"] = dict(session_id=self.session_id,
                                     start_seconds=float(source_start + self.session_offset),
                                     end_seconds=float(source_end + self.session_offset))
        return result

    def sample_interval(self, start, end):
        start = _integer(start, "start_sample")
        end = _integer(end, "end_sample")
        if end <= start:
            raise ValueError("Sample interval must have positive duration")
        return self.interval(Fraction(start, self.rate), Fraction(end, self.rate))


def map_result(result, mode="all"):
    """Deep copy a pipeline recording result, optionally adding timeline fields.

    auto: only when source_mapping was supplied; off: preserve unchanged;
    all: also map crop-local alignments into full-file coordinates without parents.
    Dataset export asr.jsonl is deliberately not an accepted input schema.
    """
    validate_mode(mode)
    if not isinstance(result, dict):
        raise ValueError("Expected a pipeline recording object")
    output = deepcopy(result)
    if mode == "off":
        return output
    source_record = result.get("source_record")
    if not isinstance(source_record, dict) or "normalized_audio" not in result:
        raise ValueError("Expected pipeline recordings/*.json, not exported dataset asr.jsonl")
    if mode == "auto" and "source_mapping" not in source_record:
        return output
    context = TimelineContext(source_record, result["normalized_audio"])
    for collection, alignment_key in (("segments", "asr_alignment"), ("references", "reference_alignment"),
                                      ("blocks", None), ("skipped_intervals", None)):
        items = output.get(collection, [])
        if not isinstance(items, list):
            raise ValueError(f"{collection} must be a list")
        for item in items:
            if not isinstance(item, dict):
                raise ValueError(f"{collection} entries must be objects")
            mapped = context.sample_interval(item.get("start_sample"), item.get("end_sample"))
            _attach(item, "timeline", mapped)
            alignment = item.get(alignment_key) if alignment_key else None
            if not isinstance(alignment, dict) or alignment.get("status") != "valid":
                continue
            if not isinstance(alignment.get("items"), list):
                raise ValueError("Valid alignment must contain an items list")
            origin = Fraction(item["start_sample"], context.rate)
            duration = Fraction(item["end_sample"] - item["start_sample"], context.rate)
            for word in alignment["items"]:
                a = _number(word.get("start_seconds"), "alignment.start_seconds")
                b = _number(word.get("end_seconds"), "alignment.end_seconds")
                if not 0 <= a <= b <= duration:
                    raise ValueError("Alignment must be local to its own ASR/reference crop")
                _attach(word, "timeline", context.interval(origin + a, origin + b))
    summary = deepcopy(context.description)
    summary["ranges"] = {}
    for key in ("scopes", "asr_scopes", "vad_sample_intervals"):
        if key in output:
            ranges = output[key]
            if not isinstance(ranges, list) or any(not isinstance(r, (list, tuple)) or len(r) != 2 for r in ranges):
                raise ValueError(f"{key} must contain sample interval pairs")
            summary["ranges"][key] = [context.sample_interval(a, b) for a, b in ranges]
    _attach(output, "timeline_mapping", summary)
    return output
