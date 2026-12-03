"""Prepare translation batches and validate replies without calling models."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

import pandas as pd

from dataflow.prompts.translation import TranslationPrompt


@dataclass
class TranslationConfig:
    """Translation protocol and provenance, independent of a serving backend."""

    direction: str
    model_revision: str
    batch_size: int = 8
    response_format: str = "json"
    model_name: str | None = None
    prompt_template: TranslationPrompt = field(init=False)

    def __post_init__(self):
        languages = {"zh-en": ("Chinese", "English"), "en-zh": ("English", "Chinese")}
        if self.direction not in languages:
            raise ValueError("direction must be zh-en or en-zh")
        if not isinstance(self.model_revision, str) or not self.model_revision.strip():
            raise ValueError("Explicit model/config revision is required")
        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer")
        self.prompt_template = TranslationPrompt(
            *languages[self.direction], response_format=self.response_format,
        )

    @property
    def system_prompt(self):
        return self.prompt_template.build_system_prompt()


@dataclass
class TranslationBatch:
    """Prompt rows and their original positional indices, including duplicate labels."""

    frame: pd.DataFrame
    positions: list


@dataclass
class TranslationPlan:
    """A working frame and unpersisted results for one translation unit."""

    frame: pd.DataFrame
    batches: list
    outputs: list
    details: list
    response_format: str
    output_key: str
    output_details_key: str


def prepare_translation_batches(
    frame,
    config,
    input_key="source",
    output_key="translation",
    output_details_key="translation_details",
):
    """Validate fields, retain invalid rows and batch valid texts in input order."""
    keys = (input_key, output_key, output_details_key)
    if (
        any(not isinstance(k, str) or not k.strip() for k in keys)
        or len(set(keys)) != 3
    ):
        raise ValueError("Input/output/details keys must be distinct nonempty strings")
    if input_key not in frame:
        raise KeyError(input_key)
    if any(k in frame for k in (output_key, output_details_key)):
        raise ValueError("Refusing to overwrite existing output columns")
    values = frame[input_key].tolist()
    details, positions = [], []
    prompt_hash = hashlib.sha256(config.system_prompt.encode()).hexdigest()
    for i, value in enumerate(values):
        valid = isinstance(value, str) and bool(value.strip())
        details.append({
            "status": "pending" if valid else "invalid_input",
            "direction": config.direction,
            "model": config.model_name if isinstance(config.model_name, str) else None,
            "model_revision": config.model_revision,
            "response_format": config.response_format,
            "semantic_verified": False,
            "prompt_sha256": prompt_hash,
        })
        if valid:
            positions.append(i)
    batches = []
    for start in range(0, len(positions), config.batch_size):
        batch = positions[start:start + config.batch_size]
        prompts = [config.prompt_template.build_prompt(values[i]) for i in batch]
        batches.append(TranslationBatch(
            pd.DataFrame({"translation_input": prompts}), batch,
        ))
    return TranslationPlan(
        frame.copy(), batches, [None] * len(values), details,
        config.response_format, output_key, output_details_key,
    )


def apply_translation_responses(plan, batch, responses):
    """Parse json/text replies; keep malformed individual replies as failed rows."""
    if not isinstance(responses, (list, tuple)) or len(responses) != len(batch.positions):
        raise RuntimeError("Translation response count does not match input count")
    for i, response in zip(batch.positions, responses):
        try:
            if plan.response_format == "text":
                if not isinstance(response, str) or not response.strip():
                    raise ValueError("Empty/nontext translation")
                text = response.strip()
                # Reject obvious wrappers without rewriting the model's translation.
                if (
                    text.startswith(("```", "<think>"))
                    or re.match(r'^\{\s*"translation"\s*:', text)
                    or re.match(
                        r"^(?:here(?:'s| is) (?:the |your )?translation|translation|译文|翻译结果)\s*[:：]",
                        text, re.IGNORECASE,
                    )
                ):
                    raise ValueError("Unexpected wrapper in plain translation")
                obj = {"translation": text}
            else:
                obj = json.loads(response) if isinstance(response, str) else None
            if (
                not isinstance(obj, dict)
                or set(obj) != {"translation"}
                or not isinstance(obj["translation"], str)
                or not obj["translation"].strip()
            ):
                raise ValueError("Invalid translation schema")
            plan.outputs[i] = obj["translation"]
            plan.details[i]["status"] = "generated"
        except ValueError:
            # Provider errors may contain credentials; do not persist raw replies.
            plan.details[i]["status"] = "invalid_response"


def finish_translation(plan):
    """Return completed results; callers persist only after every batch succeeds."""
    if any(detail["status"] == "pending" for detail in plan.details):
        raise RuntimeError("Translation batches are incomplete")
    plan.frame[plan.output_key] = plan.outputs
    plan.frame[plan.output_details_key] = plan.details
    return plan.frame
