"""Prepare source files, channels, normalization, references and scopes."""

from copy import deepcopy
from pathlib import Path
import pandas as pd
from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.speech.audio_normalization import AudioNormalizer
from dataflow.utils.speech.audio_metadata import audio_metadata
from dataflow.utils.speech import input_protocol, timeline
from dataflow.utils.speech.benchmark import BENCHMARK_LANGUAGES, file_hash
from dataflow.utils.speech.stage_support import resume_stage


@OPERATOR_REGISTRY.register()
class SpeechInputPreparer(OperatorABC):
    """Explicit evaluation applies to every task, including per-channel tasks.

    None retains automatic/per-record selection for callers that omit the setting.
    Recognition scope and segmentation remain per-record defaults.
    """

    def __init__(
        self,
        output_dir,
        language=None,
        channel_mode="select",
        channel_indices=None,
        recognition_scope=None,
        segmentation=None,
        evaluation=None,
        require_scores=False,
        timeline_mode="auto",
        reference_validator=None,
    ):
        self.logger = get_logger()
        self.logger.info(f"Initializing {self.__class__.__name__}...")
        input_protocol.validate_defaults(recognition_scope, segmentation, evaluation)
        self.normalizer = AudioNormalizer(
            output_dir=str(Path(output_dir) / "normalized_audio"),
            on_error="raise",
            channel_mode=channel_mode,
            channel_indices=channel_indices,
        )
        self.language = language
        self.channel_defaults = dict(mode=channel_mode, indices=channel_indices)
        self.input_defaults = dict(
            recognition_scope=recognition_scope,
            segmentation=segmentation,
            evaluation=evaluation,
        )
        self.require_scores = require_scores
        self.timeline_mode = timeline_mode
        self.reference_validator = reference_validator

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子读取录音来源、声道和可选参考，提取元数据、规范化音频并组织识别范围。\n\n"
                "输入参数:\n"
                "- output_dir: 规范化音频输出目录，必填\n"
                "- language: 缺省语言；None 时使用各行配置 (默认: None)\n"
                "- channel_mode/channel_indices: 声道策略和序号 (默认: 'select'/None，选择第 0 声道)；支持 all/mix\n"
                "- recognition_scope/segmentation/evaluation: 识别范围、切分及评分配置 (默认均为 None，按输入协议解析)\n"
                "- require_scores: 是否要求每个声道任务都有参考评分 (默认: False)\n"
                "- timeline_mode: 来源映射校验策略 (默认: 'auto')\n"
                "- reference_validator: 可选参考校验回调 (默认: None)\n"
                "- resume: 复用已完整落盘的准备阶段 (默认: False)\n"
                "输出参数:\n"
                "- output_key: 录音结果字段 (默认: 'speech_result')，返回该字段名\n"
                "- 每个声道任务一行，包含 source_record、normalized_audio、references、scopes、input_protocol 及 "
                "annotations\n"
            )
        else:
            return (
                "This operator prepares recording sources, channels and optional references, "
                "extracts metadata, normalizes audio and defines recognition scopes.\n\n"
                "Input Parameters:\n"
                "- output_dir: Required normalized-audio output directory\n"
                "- language: Fallback language; None uses per-row configuration (default: None)\n"
                "- channel_mode/channel_indices: Channel policy and indices (default: "
                "'select'/None, channel 0); supports all/mix\n"
                "- recognition_scope/segmentation/evaluation: Scope, segmentation and scoring "
                "configuration (default: None each; resolved from input protocol)\n"
                "- require_scores: Require reference scoring for every channel task (default: "
                "False)\n"
                "- timeline_mode: Source-mapping validation policy (default: 'auto')\n"
                "- reference_validator: Optional reference-validation callback (default: None)\n"
                "- resume: Reuse a complete persisted preparation stage (default: False)\n"
                "Output Parameters:\n"
                "- output_key: Recording result field (default: 'speech_result'); returns this "
                "field name\n"
                "- One row per channel task with source_record, normalized_audio, references, "
                "scopes, input_protocol and annotations\n"
            )

    def _resolve_channel_policy(self, row):
        policy = deepcopy(self.channel_defaults)
        override = row.get("channel_config")
        if override is not None:
            if not isinstance(override, dict) or set(override) - {"mode", "indices"}:
                raise ValueError("channel_config accepts mode and indices only")
            # Explicit inherited indices are not silently discarded on a mode switch.
            policy.update(override)
        mode, indices = self.normalizer._policy(policy["mode"], policy["indices"])
        return dict(mode=mode, indices=list(indices) if indices is not None else None)

    def _resolve_input_policy(self, row):
        row = deepcopy(row)
        for key, value in self.input_defaults.items():
            if value is not None and (key == "evaluation" or key not in row):
                row[key] = deepcopy(value)
        if "references" in row and isinstance(row["references"], list):
            for reference in row["references"]:
                if isinstance(reference, dict) and "reference_id" in reference:
                    if "id" in reference and reference["id"] != reference["reference_id"]:
                        raise ValueError("Conflicting id and reference_id")
                    reference["id"] = reference["reference_id"]
        protocol = input_protocol.resolve_protocol(row)
        if self.require_scores and protocol["evaluation"] != "reference":
            raise ValueError("Error-rate filtering requires references for every selected channel")
        return dict(row, strategy=protocol["strategy"])

    def _channel_tasks(self, parent):
        policy = parent["channel_config"]
        channels = parent["source_audio_metadata"]["channels"]
        indices = policy["indices"] if policy["mode"] == "select" else list(range(channels))
        if max(indices) >= channels:
            raise ValueError(f"Requested channel {max(indices)} but source has {channels} channels")
        keys = ["mix"] if policy["mode"] == "mix" else [str(i) for i in indices]
        per_channel = parent.get("channel_inputs")
        reference_policy = parent.get("channel_reference_policy")
        if reference_policy not in (None, "shared"):
            raise ValueError(
                "channel_reference_policy accepts shared only; otherwise use channel_inputs"
            )
        if per_channel is not None:
            if policy["mode"] == "mix":
                raise ValueError(
                    "channel_inputs cannot be used with mix; provide the mixed task reference"
                )
            if not isinstance(per_channel, dict) or set(per_channel) != set(keys):
                raise ValueError(
                    "channel_inputs must contain exactly the selected channel keys as strings"
                )
            if reference_policy or any(
                k in parent for k in ("text", "references", "translation_references")
            ):
                raise ValueError(
                    "Use channel_inputs or an explicitly shared parent reference, not both"
                )
        if (
            len(keys) > 1
            and per_channel is None
            and any(k in parent for k in ("text", "references", "translation_references"))
            and reference_policy != "shared"
        ):
            raise ValueError(
                "Multiple channels require matching references in channel_inputs or channel_reference_policy=shared"
            )
        tasks = []
        for key in keys:
            task = {
                k: deepcopy(v)
                for k, v in parent.items()
                if k not in ("channel_inputs", "channel_reference_policy")
            }
            if per_channel is not None:
                settings = per_channel[key]
                allowed = {
                    "text",
                    "references",
                    "recognition_scope",
                    "segmentation",
                    "evaluation",
                    "target_speaker",
                    "strategy",
                    "translation_references",
                    "translation_direction",
                    "translation_evaluation",
                    "reference_origin",
                }
                if not isinstance(settings, dict) or set(settings) - allowed:
                    raise ValueError(
                        "channel_inputs values accept reference and input-protocol settings only"
                    )
                task.update(deepcopy(settings))
            task["channel_config"] = (
                dict(mode="mix", indices=None)
                if key == "mix"
                else dict(mode="select", indices=[int(key)])
            )
            if len(keys) > 1:
                task["recording_id"] = parent["recording_id"] + "::ch" + key
            task["channel_task"] = dict(
                parent_recording_id=parent["recording_id"],
                key=key,
                expanded=len(keys) > 1,
                requested_policy=deepcopy(policy),
                reference_policy="per_channel"
                if per_channel is not None
                else reference_policy or "single_or_unreferenced",
            )
            input_protocol.validate_metadata(task)
            tasks.append(self._resolve_input_policy(task))
        return tasks

    def run(self, storage: DataFlowStorage, output_key="speech_result", resume=False):
        self.logger.info(f"Running {self.__class__.__name__}...")
        if resume_stage(storage, output_key, "prepare", resume):
            return output_key
        frame = storage.read("dataframe")
        rows = (
            frame["source_record"].tolist()
            if "source_record" in frame
            else frame.to_dict("records")
        )
        results, identities, generated, metadata_cache = [], set(), set(), {}
        for row in rows:
            for key in ("recording_id", "dataset", "language", "audio_path", "split"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"Input needs {key}")
            identity = row["dataset"], row["recording_id"]
            if identity in identities:
                raise ValueError("Duplicate dataset/recording_id")
            identities.add(identity)
            if row["dataset"] == "ALL" or "/" in row["dataset"]:
                raise ValueError("Invalid dataset name")
            if (
                row["split"] not in {"development", "test"}
                or row["language"] not in BENCHMARK_LANGUAGES
            ):
                raise ValueError("Explicit development/test split and zh/en/fr language required")
            if self.language is not None and row["language"] != self.language:
                raise ValueError("Input language differs from ASR serving")
            if any(
                k in row for k in ("normalization_mode", "source_audio_metadata", "channel_task")
            ):
                raise ValueError("Input contains removed or reserved processing fields")
            path = Path(row["audio_path"]).expanduser().resolve()
            if path not in metadata_cache:
                meta = audio_metadata(str(path))
                if meta is None or meta["frames"] <= 0:
                    raise ValueError(f"Invalid source audio: {path}")
                metadata_cache[path] = dict(
                    sha256=file_hash(path),
                    **{
                        k: meta[k]
                        for k in (
                            "sample_rate",
                            "channels",
                            "frames",
                            "format",
                            "subtype",
                        )
                    },
                )
            meta = metadata_cache[path]
            parent = dict(
                row,
                audio_path=str(path),
                source_audio_metadata=deepcopy(meta),
                source_sha256=meta["sha256"],
                channel_config=self._resolve_channel_policy(row),
            )
            tasks = self._channel_tasks(parent)
            normalized_frame = self.normalizer.process(
                pd.DataFrame([dict(audio_path=str(path), channel_config=parent["channel_config"])]),
                channel_config_key="channel_config",
            )
            values = normalized_frame.to_dict("records")
            by_channel = {
                (
                    "mix"
                    if parent["channel_config"]["mode"] == "mix"
                    else str(v["normalization"]["channel_index"])
                ): v
                for v in values
            }
            if len(values) != len(tasks):
                raise ValueError("Normalizer channel count mismatch")
            for task in tasks:
                identity = task["dataset"], task["recording_id"]
                if identity in generated:
                    raise ValueError("Generated channel ID collides with another task")
                generated.add(identity)
                v = by_channel[task["channel_task"]["key"]]
                normalized = dict(
                    path=v["normalized_audio_path"],
                    sha256=v["normalization"]["normalized_wav_sha256"],
                    normalization=v["normalization"],
                )
                input_protocol.validate_normalization(task, normalized)
                refs, all_refs, scopes, protocol = input_protocol.prepare_input(
                    task, normalized["normalization"]["normalized_frames"], 16000
                )
                for ref in all_refs:
                    ref["reference_id"] = ref["id"]
                if (
                    self.timeline_mode == "all"
                    or self.timeline_mode == "auto"
                    and "source_mapping" in task
                ):
                    timeline.TimelineContext(task, normalized)
                results.append(
                    dict(
                        dataset=task["dataset"],
                        recording_id=task["recording_id"],
                        language=task["language"],
                        split=task["split"],
                        strategy=task["strategy"],
                        source_sha256=task["source_sha256"],
                        source_record=task,
                        normalized_audio=normalized,
                        references=refs,
                        all_references=all_refs,
                        scopes=[list(x) for x in scopes],
                        input_protocol=protocol,
                        evaluation_status="scored"
                        if protocol["evaluation"] == "reference"
                        else "not_requested",
                        uses_official_target_scope=protocol["scope_mode"] == "target",
                        uses_reference_time_scope=protocol["reference_times_used_for_recognition"],
                        annotations={
                            k: dict(status="not_run", items=None) for k in ("sed", "diarization")
                        },
                    )
                )
        if not results:
            raise ValueError("Empty input is not a passing evaluation")
        if self.reference_validator is not None:
            self.reference_validator([r["source_record"] for r in results])
        storage.write(pd.DataFrame({output_key: results}))
        return output_key
