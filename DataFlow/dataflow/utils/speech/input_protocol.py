"""Explicit ASR scope, segmentation and reference-use contract.

File/channel routing is orthogonal to this contract. All interval coordinates
refer to the input file, in seconds; normalization preserves its time origin.
"""

import math


VERSION = "speech-input-protocol-2"
STRATEGY_SCOPE = {
    "provided_segments": ("full_audio", "preserve"),
    "mixed_meeting_pauses": ("full_audio", "pauses"),
    "target_speaker_scope": ("target", "pauses"),
    "target_scope": ("target", "pauses"),
    "provided_scope": ("provided_intervals", "pauses"),
}
PROVENANCE = {"reference_annotations", "user_provided", "external_prediction"}


def validate_scope(scope):
    """Validate scope structure for both global defaults and per-record options."""
    if not isinstance(scope, dict) or set(scope) - {"mode", "intervals", "provenance"}:
        raise ValueError(
            "recognition_scope accepts mode, intervals and provenance only"
        )
    mode = scope.get("mode")
    if not isinstance(mode, str) or mode not in {
        "full_audio",
        "target",
        "target_speaker",
        "provided_intervals",
    }:
        raise ValueError("Unknown recognition_scope mode")
    if mode == "provided_intervals":
        if not isinstance(scope.get("intervals"), list) or not scope["intervals"]:
            raise ValueError("provided_intervals requires a nonempty intervals list")
        provenance = scope.get("provenance")
        if not isinstance(provenance, str) or provenance not in PROVENANCE:
            raise ValueError("Provided intervals require explicit provenance")
    elif set(scope) != {"mode"}:
        raise ValueError("intervals/provenance apply only to provided_intervals")


def validate_segmentation(segmentation):
    if not isinstance(segmentation, str) or segmentation not in {"preserve", "pauses"}:
        raise ValueError("segmentation must be preserve or pauses")


def validate_evaluation(evaluation):
    if not isinstance(evaluation, str) or evaluation not in {"reference", "none"}:
        raise ValueError("evaluation must be reference or none")


def validate_defaults(scope, segmentation, evaluation):
    """Validate supplied global options without requiring record-specific references."""
    if scope is not None:
        validate_scope(scope)
    if segmentation is not None:
        validate_segmentation(segmentation)
    if evaluation is not None:
        validate_evaluation(evaluation)


def resolve_protocol(record):
    """Resolve legacy strategies without guessing policy from dataset names."""
    strategy = record.get("strategy")
    if strategy is not None and (
        not isinstance(strategy, str) or strategy not in STRATEGY_SCOPE
    ):
        raise ValueError("Unknown strategy")
    legacy_mode, legacy_segmentation = STRATEGY_SCOPE.get(
        strategy, ("full_audio", "pauses")
    )
    scope = record.get("recognition_scope", {"mode": legacy_mode})
    validate_scope(scope)
    requested_mode = scope["mode"]
    # The legacy spelling still requires a speaker; target also accepts the
    # timed references already assigned to the selected file/channel task.
    mode = "target" if requested_mode == "target_speaker" else requested_mode
    segmentation = record.get("segmentation", legacy_segmentation)
    validate_segmentation(segmentation)
    if strategy is not None and (
        mode != legacy_mode
        or strategy in {"provided_segments", "mixed_meeting_pauses"}
        and segmentation != legacy_segmentation
    ):
        raise ValueError(
            "strategy conflicts with explicit recognition scope/segmentation"
        )
    intervals = scope["intervals"] if mode == "provided_intervals" else None
    provenance = (
        scope["provenance"]
        if mode == "provided_intervals"
        else ("reference_annotations" if mode == "target" else "full_input_audio")
    )
    target = record.get("target_speaker")
    if target is not None:
        if mode != "target":
            raise ValueError("target_speaker requires target recognition_scope")
        if not isinstance(target, str) or not target.strip():
            raise ValueError("target_speaker must be a nonempty speaker ID")
    if (
        requested_mode == "target_speaker" or strategy == "target_speaker_scope"
    ) and target is None:
        raise ValueError("Legacy target_speaker mode/strategy requires target_speaker")
    if mode == "target" and (
        not isinstance(record.get("references"), list) or not record["references"]
    ):
        raise ValueError(
            "target requires nonempty timed references; use provided_intervals for independent ranges"
        )
    evaluation = record.get(
        "evaluation",
        "reference" if "references" in record or "text" in record else "none",
    )
    validate_evaluation(evaluation)
    if (
        evaluation == "reference"
        and "references" not in record
        and "text" not in record
    ):
        raise ValueError(
            "Reference evaluation requires references or text; use evaluation=none for unlabelled audio"
        )
    if (
        "references" in record
        and "text" in record
        and record.get("recognition_scope") is not None
    ):
        raise ValueError("Use references or whole-file text, not both")
    if mode == "target":
        effective_strategy = (
            "target_speaker_scope" if target is not None else "target_scope"
        )
    else:
        effective_strategy = strategy or (
            "provided_scope"
            if mode == "provided_intervals"
            else "provided_segments"
            if segmentation == "preserve"
            else "mixed_meeting_pauses"
        )
    return dict(
        version=VERSION,
        strategy=effective_strategy,
        scope_mode=mode,
        segmentation=segmentation,
        scope_provenance=provenance,
        intervals=intervals,
        target_speaker=target,
        evaluation=evaluation,
        reference_times_used_for_recognition=provenance == "reference_annotations",
        reference_text_used_for_recognition=False,
        time_base="input_file_seconds",
        interval_convention="half_open",
        reference_order=["start_sample", "id"],
        scoring="common_blocks_no_split_reference_or_asr; not speaker-attributed/cpWER",
    )


def interval_samples(item, frames, sr, label="Interval"):
    if not isinstance(item, dict):
        raise ValueError(f"{label} must be an object")
    times = item.get("start_seconds"), item.get("end_seconds")
    if any(
        isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t)
        for t in times
    ):
        raise ValueError(f"{label} boundaries must be finite seconds")
    a, b = times
    if not 0 <= a < b <= frames / sr:
        raise ValueError(f"{label} lies outside the recording")
    a, b = round(a * sr), round(b * sr)
    if not 0 <= a < b <= frames:
        raise ValueError(f"{label} is empty at the normalized sample rate")
    return a, b


def union(intervals):
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def prepare_input(record, frames, sr=16000):
    """Validate references and resolve scopes before invoking any model.

    A missing reference is not an explicitly empty reference. Out-of-scope
    references are rejected, never silently dropped or proportionally cropped.
    """
    protocol = resolve_protocol(record)
    mode = protocol["scope_mode"]
    if record.get("strategy") == "provided_segments" and "text" in record:
        raw = [
            dict(
                id="reference",
                start_seconds=0,
                end_seconds=frames / sr,
                text=record["text"],
                speaker_id=record.get("target_speaker"),
            )
        ]
    elif "references" in record:
        raw = record["references"]
        if not isinstance(raw, list):
            raise ValueError(
                "references must be a list; [] means a known empty reference"
            )
    elif "text" in record:
        if mode != "full_audio":
            raise ValueError(
                "Whole-file text requires full_audio scope; use timed references for intervals"
            )
        raw = [
            dict(
                id="reference",
                start_seconds=0,
                end_seconds=frames / sr,
                text=record["text"],
            )
        ]
    else:
        raw = []
    refs, seen = [], set()
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise ValueError("Reference must contain text")
        rid = item.get("id")
        if not isinstance(rid, str) or not rid or rid in seen:
            raise ValueError(
                "Reference IDs must be nonempty and unique within a recording"
            )
        seen.add(rid)
        a, b = interval_samples(item, frames, sr, f"Reference {rid}")
        refs.append(dict(item, start_sample=a, end_sample=b))
    refs.sort(key=lambda x: (x["start_sample"], x["id"]))
    selected = refs
    if mode == "target":
        if protocol["target_speaker"] is not None:
            if any(
                not isinstance(x.get("speaker_id"), str) or not x["speaker_id"]
                for x in refs
            ):
                raise ValueError("Speaker-target references must carry speaker_id")
            selected = [
                x for x in refs if x["speaker_id"] == protocol["target_speaker"]
            ]
        if not selected:
            raise ValueError("No reference intervals for the selected target")
        scopes = union((r["start_sample"], r["end_sample"]) for r in selected)
    elif mode == "provided_intervals":
        for item in protocol["intervals"]:
            if not isinstance(item, dict) or set(item) != {
                "start_seconds",
                "end_seconds",
            }:
                raise ValueError(
                    "Provided intervals accept start_seconds/end_seconds only"
                )
        scopes = union(
            interval_samples(item, frames, sr) for item in protocol["intervals"]
        )
        for ref in selected:
            if not any(
                a <= ref["start_sample"] < ref["end_sample"] <= b for a, b in scopes
            ):
                raise ValueError(
                    f"Reference {ref['id']} crosses or lies outside recognition scope; supply matching complete references"
                )
    else:
        scopes = [(0, frames)]
    return selected, refs, scopes, protocol


def validate_metadata(record):
    for field in ("unit_id", "scene", "reference_origin"):
        value = record.get(field)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{field} must be a nonempty string or null")
    if record.get("reference_origin") is not None and not any(
        k in record for k in ("references", "text")
    ):
        raise ValueError("reference_origin requires actual input references or text")


def validate_normalization(record, normalized):
    from fractions import Fraction

    source, norm = record["source_audio_metadata"], normalized["normalization"]
    if (
        source["sha256"] != record["source_sha256"]
        or source["sha256"] != norm["source_sha256"]
        or source["sample_rate"] != norm["source_sample_rate"]
        or source["channels"] != norm["source_channels"]
    ):
        raise ValueError("Source audio metadata disagrees with normalization")
    if norm["normalized_sample_rate"] != 16000 or norm["normalized_channels"] != 1:
        raise ValueError("Release format requires 16 kHz mono normalization")
    if normalized["sha256"] != norm["normalized_wav_sha256"]:
        raise ValueError("Normalized audio hash disagrees with normalization metadata")
    duration = Fraction(source["frames"], source["sample_rate"])
    normalized_duration = Fraction(norm["normalized_frames"], 16000)
    tolerance = Fraction(1, 16000) + Fraction(1, source["sample_rate"])
    if abs(normalized_duration - duration) > tolerance:
        raise ValueError(
            "Source and normalized durations differ; cannot declare full-source preprocessing"
        )


