"""Adapt recording transcripts to text translation plans, without model calls."""

from dataclasses import dataclass

import pandas as pd

from dataflow.utils.translation import (
    TranslationPlan,
    finish_translation,
    prepare_translation_batches,
)


@dataclass
class RecordingTranslation:
    """A recording target, text plan and reference-scope provenance."""

    record: dict
    plan: TranslationPlan
    metadata: dict
    skipped: bool


def prepare_recording_translations(frame, config, input_record_key="speech_result"):
    """Prepare all recordings before requests; preserve one request per valid recording.

    The caller owns a deep working copy of nested recordings. References are only
    attached to the output metadata, never included in prompt rows.
    """
    if not isinstance(input_record_key, str) or not input_record_key.strip():
        raise ValueError("input_record_key must be a nonempty string")
    if input_record_key not in frame:
        raise KeyError(input_record_key)
    tasks = []
    for record in frame[input_record_key]:
        if "speech_translation" in record:
            raise ValueError("Recording translation already exists")
        if record["language"] != config.direction.split("-")[0]:
            raise ValueError("Translation direction must match the ASR language")
        selected = record.get("selection", {}).get("segment_ids")
        segments = [
            s for s in record["segments"] if selected is None or s["id"] in selected
        ]
        source = " ".join(s["transcript"] for s in segments)
        full = len(segments) == len(record["segments"])
        refs = record["source_record"].get("translation_references") if full else None
        if refs is not None and (
            not isinstance(refs, list)
            or not refs
            or any(not isinstance(r, str) or not r.strip() for r in refs)
        ):
            raise ValueError("translation_references must be a nonempty string list")
        plan = prepare_translation_batches(pd.DataFrame({"source": [source]}), config)
        metadata = {
            "source": source,
            "direction": config.direction,
            "segment_ids": [s["id"] for s in segments],
            "unit": "processing_record",
            "references": refs,
            "evaluation_status": "pending" if refs else (
                "not_requested" if full else "not_scored_filtered_scope"
            ),
        }
        tasks.append(RecordingTranslation(
            record, plan, metadata,
            selected is not None and not segments and bool(record["segments"]),
        ))
    return tasks


def apply_recording_translations(tasks):
    """Attach completed translations and selection-aware provenance in memory."""
    rows = [finish_translation(task.plan).iloc[0] for task in tasks]
    for task, row in zip(tasks, rows):
        details = row["translation_details"]
        if task.skipped:
            details["status"] = "skipped_by_filter"
        task.record["speech_translation"] = dict(
            source=task.metadata["source"],
            translation=row["translation"],
            translation_details=details,
            **{k: v for k, v in task.metadata.items() if k != "source"},
        )
