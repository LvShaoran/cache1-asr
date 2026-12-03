"""Prepare reading-text batches and apply responses, without calling operators."""

import hashlib
import json
from dataclasses import dataclass

import pandas as pd


@dataclass
class SmoothingBatch:
    """Prompt rows and corresponding segments in a working copy of recordings."""

    frame: pd.DataFrame
    segments: list


def prepare_smoothing_batches(
    frame,
    prompt_template,
    batch_size=8,
    input_record_key="speech_result",
    input_key="transcript",
    output_key="smoothed_transcript",
    output_details_key="smoothing_details",
):
    """Initialize segment results and batch valid texts within each recording.

    The caller owns the working copy and writes it only after all batches succeed.
    Empty and invalid inputs are marked locally and never sent to the model.
    """
    keys = (input_key, output_key, output_details_key)
    if (
        any(not isinstance(k, str) or not k.strip() for k in keys)
        or len(set(keys)) != 3
    ):
        raise ValueError(
            "Input, output and details keys must be distinct nonempty strings"
        )
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer")
    if input_record_key not in frame:
        raise KeyError(input_record_key)

    prompt_hash = hashlib.sha256(
        prompt_template.build_system_prompt().encode("utf-8")
    ).hexdigest()
    batches = []
    for record in frame[input_record_key]:
        selected = record.get("selection", {}).get("segment_ids")
        segments = [
            s for s in record["segments"] if selected is None or s["id"] in selected
        ]
        if any(output_key in s or output_details_key in s for s in segments):
            raise ValueError("Smoothing output already exists")
        valid = []
        for segment in segments:
            value = segment[input_key]
            segment[output_key] = None
            details = {
                "status": "invalid_input",
                "changed": None,
                "input_key": input_key,
                "method": "llm_conservative_smoothing",
                "prompt_sha256": prompt_hash,
                "faithfulness_verified": False,
            }
            segment[output_details_key] = details
            if isinstance(value, str):
                if value.strip():
                    valid.append(segment)
                else:
                    segment[output_key] = value
                    details.update(status="empty_input", changed=False)
        for start in range(0, len(valid), batch_size):
            targets = valid[start : start + batch_size]
            prompts = [prompt_template.build_prompt(s[input_key]) for s in targets]
            batches.append(
                SmoothingBatch(pd.DataFrame({"smoothing_input": prompts}), targets)
            )
    return batches


def apply_smoothing_responses(
    batch,
    responses,
    input_key="transcript",
    output_key="smoothed_transcript",
    output_details_key="smoothing_details",
):
    """Validate model JSON and add a separate reading version to target segments."""
    if not isinstance(responses, (list, tuple)) or len(responses) != len(
        batch.segments
    ):
        raise RuntimeError("Smoothing response count does not match input count")
    for segment, response in zip(batch.segments, responses):
        details = segment[output_details_key]
        details["raw_response"] = response if isinstance(response, str) else None
        try:
            parsed = json.loads(response) if isinstance(response, str) else None
            if (
                not isinstance(parsed, dict)
                or set(parsed) != {"smoothed_text"}
                or not isinstance(parsed["smoothed_text"], str)
                or not parsed["smoothed_text"].strip()
            ):
                raise ValueError(
                    "Expected a JSON object containing nonempty smoothed_text only"
                )
            segment[output_key] = parsed["smoothed_text"]
            details.update(
                status="generated", changed=segment[output_key] != segment[input_key]
            )
        except ValueError:
            details.update(status="invalid_response")
