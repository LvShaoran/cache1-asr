"""Independent text translation benchmark with frozen inputs and resumable batches."""
import fcntl
import hashlib
import json
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from dataflow.operators.core_text import PromptedGenerator
from dataflow.operators.translation import TranslationQualityEvaluator
from dataflow.operators.translation.eval.translation_quality_evaluator import (
    validate_records,
)
from dataflow.utils.storage import DataFlowStorage
from dataflow.utils.translation import (
    TranslationConfig,
    apply_translation_responses,
    finish_translation,
    prepare_translation_batches,
)

# Edit these settings, then run: python translation_benchmark_pipeline.py
# This is text translation only; no audio/channel/segmentation parameters.
RUN_CONFIG = {
    "first_entry_file_name": "",
    "output_dir": "./translation_benchmark_output",
    "api_url": "", "model": "", "model_revision": "",
    "api_key_env": "DF_API_KEY",
    "batch_size": 8, "response_format": "json",
    "temperature": 0.0, "max_tokens": 2048,
}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    allow_nan=False).encode("utf-8")).hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


class FrameStorage(DataFlowStorage):
    def __init__(self, rows):
        self.frame = pd.DataFrame(rows)

    def read(self, output_type):
        return self.frame.copy()

    def write(self, data):
        self.frame = data.copy()
        return "memory"

    def get_keys_from_dataframe(self):
        return self.frame.columns.tolist()


class TranslationBenchmarkPipeline:
    """Source-only generation → corpus BLEU/chrF for each dataset/split/direction.

    Records require sample_id, dataset, split, direction, source and references.
    No acquisition, filtering, ASR, smoothing, semantic judging or model startup.
    Checkpoints bind to input, prompt, code, service revision and configuration.
    """
    VERSION = "translation-benchmark-1"

    def __init__(self, llm_serving, first_entry_file_name, output_dir,
                 model_revision, batch_size=8, response_format="json"):
        self.input_path = Path(first_entry_file_name).expanduser().resolve()
        self.out = Path(output_dir).expanduser().resolve()
        if self.input_path == self.out or self.out in self.input_path.parents:
            raise ValueError("Input must be outside the output directory")
        if not callable(getattr(llm_serving, "generate_from_input", None)):
            raise ValueError("A text LLM serving is required")
        self.translation_configs = {
            d: TranslationConfig(d, model_revision, batch_size, response_format,
                                 model_name=getattr(llm_serving, "model_name", None))
            for d in ("zh-en", "en-zh")
        }
        self.generators = {
            d: PromptedGenerator(llm_serving, system_prompt=config.system_prompt,
                                 json_schema=None)
            for d, config in self.translation_configs.items()
        }
        self.evaluator = TranslationQualityEvaluator()  # Preflight before any model call.
        self.batch_size = batch_size
        model = getattr(llm_serving, "model_name", None)
        self.config = dict(version=self.VERSION, revision=model_revision, batch_size=batch_size,
                           model=model if isinstance(model, str) else None, response_format=response_format,
                           adapter=f"{type(llm_serving).__module__}.{type(llm_serving).__name__}",
                           endpoint_sha256=digest(getattr(llm_serving, "api_url", None)),
                           decoding_sha256=digest(getattr(llm_serving, "configs", {})),
                           sacrebleu_version=self.evaluator.version,
                           prompts={d: digest(g.system_prompt) for d, g in self.generators.items()},
                           code_sha256={name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                                        for name, path in self._code_paths().items()})

    @staticmethod
    def _code_paths():
        import inspect

        from dataflow.prompts.translation import TranslationPrompt

        return dict(pipeline=__file__, generator=inspect.getfile(PromptedGenerator),
                    translation_utils=inspect.getfile(TranslationConfig),
                    prompt=inspect.getfile(TranslationPrompt),
                    evaluator=inspect.getfile(TranslationQualityEvaluator))

    def _inputs(self):
        rows = []
        with self.input_path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"Invalid JSON on line {line_number}; source preserved") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Line {line_number} must be an object")
                if any(key in row for key in ("translation", "translation_details")):
                    raise ValueError(f"Line {line_number} already contains translation outputs")
                rows.append(row)
        validate_records(rows)
        # Reject non-finite metadata as well, before creating files or calling a model.
        digest(rows)
        return rows

    def _status(self, stage, **details):
        save(self.out / "status.json", dict(stage=stage,
             updated_at=datetime.now(timezone.utc).isoformat(), **details))

    def forward(self):
        rows = self._inputs()
        manifest = dict(config=self.config, records_sha256=digest(rows), total=len(rows))
        self.out.mkdir(parents=True, exist_ok=True)
        with (self.out / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Another translation run holds this output directory") from exc
            path = self.out / "manifest.json"
            if path.exists():
                if json.loads(path.read_text(encoding="utf-8")) != manifest:
                    raise ValueError("Frozen input/config/code differs; choose a new output directory")
            else:
                if any(p.name != ".lock" for p in self.out.iterdir()):
                    raise ValueError("Refusing to overwrite an unrecognized output directory")
                save(path, manifest)
            try:
                return self._run(rows, manifest)
            except Exception as exc:
                # Do not serialize provider exception messages or credentials.
                self._status("failed", error_type=type(exc).__name__, total=len(rows),
                             note="Completed batch checkpoints preserved; rerun same input/config to resume")
                raise

    def run(self):
        """Compatibility alias; forward() is the repository-style pipeline entry."""
        return self.forward()

    def _run(self, rows, manifest):
        grouped = defaultdict(list)
        for index, row in enumerate(rows):
            grouped[row["direction"]].append(index)
        translated, completed = [None] * len(rows), 0
        checkpoint_dir = self.out / "batches"
        checkpoint_dir.mkdir(exist_ok=True)
        self._status("translating", total=len(rows), completed=0)
        for direction, positions in sorted(grouped.items()):
            for start in range(0, len(positions), self.batch_size):
                indices = positions[start:start + self.batch_size]
                batch = [rows[i] for i in indices]
                request = dict(manifest_sha256=digest(manifest), indices=indices, rows=batch)
                checkpoint = checkpoint_dir / (digest(request) + ".json")
                if checkpoint.exists():
                    envelope = json.loads(checkpoint.read_text(encoding="utf-8"))
                    result = envelope.get("result")
                    if (envelope.get("request_sha256") != digest(request)
                            or envelope.get("result_sha256") != digest(result)
                            or not isinstance(result, list) or len(result) != len(batch)):
                        raise ValueError("Corrupt translation checkpoint; original preserved")
                else:
                    plan = prepare_translation_batches(
                        pd.DataFrame(batch), self.translation_configs[direction],
                    )
                    for prompt_batch in plan.batches:
                        storage = FrameStorage(prompt_batch.frame.to_dict("records"))
                        output_key = self.generators[direction].run(
                            storage, input_key="translation_input",
                            output_key="translation_response",
                        )
                        if output_key is None:
                            raise RuntimeError("Translation generation failed")
                        apply_translation_responses(
                            plan, prompt_batch, storage.frame[output_key].tolist(),
                        )
                    output_frame = finish_translation(plan)
                    # Retain original dictionaries exactly, including optional metadata.
                    result = [dict(original, translation=output["translation"],
                                   translation_details=output["translation_details"])
                              for original, output in zip(batch, output_frame.to_dict("records"))]
                    save(checkpoint, dict(request_sha256=digest(request), result=result,
                                          result_sha256=digest(result)))
                for index, output in zip(indices, result):
                    translated[index] = output
                completed += len(batch)
                self._status("translating", total=len(rows), completed=completed)
        summary = self.evaluator.evaluate(translated)
        summary.update(manifest_sha256=digest(manifest), total=len(rows))
        temporary = self.out / "translations.jsonl.tmp"
        with temporary.open("w", encoding="utf-8") as stream:
            for row in translated:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(self.out / "translations.jsonl")
        save(self.out / "summary.json", summary)
        failed = sum(g["failed"] for g in summary["groups"])
        self._status("complete" if not failed else "completed_with_failures",
                     total=len(rows), completed=len(rows), failed=failed)
        return summary


def main(config=None):
    """Edit RUN_CONFIG to select inputs/model; no command-line arguments required."""
    config = deepcopy(RUN_CONFIG if config is None else config)
    if set(config) != set(RUN_CONFIG):
        raise ValueError("RUN_CONFIG must contain exactly the documented text-translation settings")
    for key in ("first_entry_file_name", "output_dir", "api_url", "model", "model_revision", "api_key_env"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"Set {key} in RUN_CONFIG before running this pipeline")
    if not Path(config["first_entry_file_name"]).expanduser().is_file():
        raise FileNotFoundError(config["first_entry_file_name"])
    for key in ("batch_size", "max_tokens"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if config["response_format"] not in ("json", "text"):
        raise ValueError("response_format must be json or text")
    if type(config["temperature"]) not in (float, int) or not 0 <= config["temperature"] <= 2:
        raise ValueError("temperature must be finite and between 0 and 2")
    from dataflow.serving.api_llm_serving_request import APILLMServing_request
    serving = APILLMServing_request(api_url=config["api_url"], key_name_of_api_key=config["api_key_env"],
                                   model_name=config["model"], temperature=config["temperature"],
                                   max_workers=config["batch_size"], max_tokens=config["max_tokens"])
    try:
        pipeline = TranslationBenchmarkPipeline(serving, config["first_entry_file_name"], config["output_dir"],
                                               config["model_revision"], config["batch_size"], response_format=config["response_format"])
        summary = pipeline.forward()
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return summary
    finally:
        serving.cleanup()


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 1:
        raise SystemExit("Configure RUN_CONFIG in this file and run without command-line arguments")
    main()
