"""Annotate each audio row with relative, possibly overlapping sound events."""

import math
from numbers import Real
from pathlib import Path
from typing import Protocol

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage
from dataflow.utils.speech.sound_events import validate_labels, validate_options


class SoundEventServingProtocol(Protocol):
    def get_labels(self) -> list: ...

    def detect(
        self,
        audio_paths,
        threshold=0.5,
        labels=None,
        min_duration_seconds=0.0,
        merge_gap_seconds=0.0,
    ) -> list:
        """Return one event list or None per path; global errors raise."""
        ...


@OPERATOR_REGISTRY.register()
class SoundEventDetectionGenerator(OperatorABC):
    """Annotate each audio row with relative, possibly overlapping sound events."""

    def __init__(
        self,
        serving: SoundEventServingProtocol,
        threshold: float = 0.5,
        labels: list = None,
        min_duration_seconds: float = 0.0,
        merge_gap_seconds: float = 0.0,
        merge_events: bool = False,
        event_merge_gap_seconds: float = 0.0,
    ):
        validate_options(threshold, labels, min_duration_seconds, merge_gap_seconds)
        if any(
            not callable(getattr(serving, name, None))
            for name in ("get_labels", "detect")
        ):
            raise TypeError(
                "serving must implement get_labels() and detect(audio_paths, ...)"
            )
        if not isinstance(merge_events, bool):
            raise ValueError("merge_events must be boolean")
        from dataflow.utils.speech.events import EventMerger

        self.event_merger = (
            EventMerger(event_merge_gap_seconds) if merge_events else None
        )
        self.serving = serving
        self.threshold = threshold
        self.labels = list(labels) if labels is not None else None
        self.min_duration_seconds = min_duration_seconds
        self.merge_gap_seconds = merge_gap_seconds
        self.logger = get_logger()
        self.logger.info(f"Initializing {self.__class__.__name__}...")

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子检测音频中的声音事件，生成事件类别、起止时间和置信度。\n\n"
                "输入参数:\n"
                "- serving: 实现get_labels()和detect()的声音事件检测服务\n"
                "- threshold: 检测阈值，默认0.5，范围(0,1]\n"
                "- labels: 模型原始标签列表，默认None，检测全部类别\n"
                "- min_duration_seconds: 最短事件时长，默认0，范围[0,120]，单位秒\n"
                "- merge_gap_seconds: 片段内同类事件的最大合并间隔，默认0，范围[0,5]，单位秒\n"
                "- input_audio_key: 音频路径列，默认'window_audio_path'\n"
                "- input_record_key: 录音结构输入；merge_events=True将跨窗合并结果写入sed.merged_items，原始items仍用于路由\n"
                "输出参数:\n"
                "- output_key: 声音事件结果列，默认'sound_events'\n"
                "- 返回output_key；保留原行原列，一行输入对应一行输出，仅新增事件列表\n"
                "- 每项含label、start_seconds、end_seconds、confidence\n"
                "- 时间相对输入片段起点，单位秒，不添加原录音偏移；允许事件时间重叠\n"
                "- 校验标签、有限非负时间、起止顺序、音频时长边界及[0,1]置信度\n"
                "- 允许结束时间因六位小数舍入超出片段时长最多1微秒，并裁回实际时长\n"
                "- 置信度为服务返回的事件区间平均帧分数，包含合并间隔，不代表检测正确的概率\n"
                "- 成功但未检出事件输出[]，不等于静音；单条音频无效或结果无效输出None并记录日志\n"
                "- 服务不可达、请求配置错误、整体协议错误或返回数量不匹配抛出异常，不写入本步结果\n"
                "- 输出列冲突报错；先合并片段内同类事件间隔，再过滤短事件；不处理跨窗口合并\n"
            )
        else:
            return (
                "This operator detects sound events and produces labels, time intervals and "
                "confidence scores.\n\n"
                "Input Parameters:\n"
                "- serving: Sound event detection service implementing get_labels() and detect()\n"
                "- threshold: Detection threshold, default 0.5, range (0,1]\n"
                "- labels: Original model labels, default None to detect all classes\n"
                "- min_duration_seconds: Minimum event duration in seconds, default 0, range "
                "[0,120]\n"
                "- merge_gap_seconds: Maximum same-class merge gap within a clip in seconds, "
                "default 0, range [0,5]\n"
                "- input_audio_key: Local audio path column, default 'window_audio_path'\n"
                "- input_record_key: recording mode; merge_events writes merged_items, retaining original"
                " items for routing\n"
                "Output Parameters:\n"
                "- output_key: Sound event output column, default 'sound_events'\n"
                "- Returns output_key; preserves all rows/columns and adds one event list per row\n"
                "- Each event contains label, start_seconds, end_seconds and confidence\n"
                "- Times are relative to the input clip in seconds; no source offsets; overlapping "
                "events allowed\n"
                "- Validates labels, finite nonnegative ordered times within audio duration and "
                "confidence in [0,1]\n"
                "- Allows up to 1 microsecond of end-time rounding overflow and clamps it to audio "
                "duration\n"
                "- Confidence is the service's mean frame score over the event interval, including "
                "merged gaps, not accuracy probability\n"
                "- [] means successful detection without events, not proven silence; invalid "
                "audio/results get None with logs\n"
                "- Service connection, configuration, protocol or response-count errors raise "
                "without writing this step\n"
                "- Rejects output collisions; merges same-class gaps before filtering short events;"
                " no cross-window merging\n"
            )

    @staticmethod
    def _validate_events(items, duration, allowed_labels):
        if not isinstance(items, list):
            raise ValueError("Missing event list")
        result = []
        for item in items:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("label"), str)
                or item["label"] not in allowed_labels
            ):
                raise ValueError("Invalid event label")
            start, end, score = (
                item.get(k) for k in ("start_seconds", "end_seconds", "confidence")
            )
            if any(
                isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
                for v in (start, end, score)
            ):
                raise ValueError("Event times and confidence must be finite numbers")
            # The service serializes seconds to six decimals. A final frame
            # clipped to the exact sample duration can round up by 0.5 us.
            if (
                not (0 <= start <= end <= duration + 1e-6 and start <= duration)
                or not 0 <= score <= 1
            ):
                raise ValueError("Invalid event interval or confidence")
            result.append(
                dict(
                    label=item["label"],
                    start_seconds=float(start),
                    end_seconds=float(min(end, duration)),
                    confidence=float(score),
                )
            )
        return sorted(
            result, key=lambda e: (e["start_seconds"], e["end_seconds"], e["label"])
        )

    def run(
        self,
        storage: DataFlowStorage,
        input_audio_key: str = "window_audio_path",
        output_key: str = "sound_events",
        input_record_key=None,
        output_window_dir=None,
        progress_dir=None,
        resume=False,
    ):
        self.logger.info(f"Running {self.__class__.__name__}...")
        if input_record_key is not None:
            return self._recordings(
                storage, input_record_key, output_window_dir, progress_dir, resume
            )
        frame = self._process_frame(
            storage.read("dataframe"), input_audio_key, output_key
        )
        storage.write(frame)
        return output_key

    def _process_frame(self, frame, audio_key, output_key):
        import soundfile as sf

        if (
            any(
                not isinstance(k, str) or not k.strip() for k in (audio_key, output_key)
            )
            or audio_key == output_key
        ):
            raise ValueError("Input/output columns must be distinct nonempty strings")
        self.audio_key, self.output_key = audio_key, output_key
        frame = frame.copy()
        if output_key in frame.columns:
            raise ValueError(f"Output column already exists: {output_key}")
        if audio_key not in frame.columns:
            if not frame.empty:
                raise KeyError(audio_key)
            frame[audio_key] = []
        outputs, positions, paths, durations = [None] * len(frame), [], [], []
        for position, audio in enumerate(frame[audio_key].tolist()):
            try:
                if not isinstance(audio, str) or not audio.strip():
                    raise ValueError("Expected a local audio path")
                path = str(Path(audio).expanduser().resolve())
                info = sf.info(path)
                if info.frames <= 0 or info.samplerate <= 0:
                    raise ValueError("Empty audio")
                positions.append(position)
                paths.append(path)
                durations.append(info.frames / info.samplerate)
            except (ValueError, TypeError, OSError, RuntimeError) as exc:
                self.logger.warning(
                    f"Cannot detect sound events for row {position}: {exc}"
                )
        if positions:
            known = set(validate_labels(self.serving.get_labels()))
            if self.labels is not None and not set(self.labels) <= known:
                raise ValueError("Unknown requested SED labels")
            allowed = known if self.labels is None else set(self.labels)
            results = self.serving.detect(
                paths,
                threshold=self.threshold,
                labels=self.labels,
                min_duration_seconds=self.min_duration_seconds,
                merge_gap_seconds=self.merge_gap_seconds,
            )
            if not isinstance(results, (list, tuple)) or len(results) != len(paths):
                raise RuntimeError("SED response count does not match input count")
            for position, items, duration in zip(positions, results, durations):
                try:
                    outputs[position] = self._validate_events(items, duration, allowed)
                except (ValueError, TypeError) as exc:
                    self.logger.warning(
                        f"Invalid sound events for row {position}: {exc}"
                    )
        frame[output_key] = pd.array(outputs, dtype=object)
        return frame

    def _recordings(
        self, storage, record_key, window_dir, progress_dir=None, resume=False
    ):
        from dataflow.utils.speech.windows import AudioWindowSplitter
        from dataflow.utils.speech.events import EventMerger, merge_record_events
        from dataflow.utils.speech.stage_support import (
            update_records,
            SpeechProgress,
            resume_stage,
        )
        from dataflow.utils.speech import sed_routing

        if window_dir is None:
            raise ValueError("window_dir required for whole-recording SED")
        if resume_stage(storage, record_key, "sed", resume):
            return record_key
        progress = SpeechProgress(progress_dir, resume)
        window_generator = AudioWindowSplitter(
            window_dir, window_seconds=100, hop_seconds=100, context_seconds=10
        )

        def detect(result):
            window_frame = window_generator.process(
                pd.DataFrame(
                    [dict(normalized_audio_path=result["normalized_audio"]["path"])]
                )
            )
            windows, events = [], []
            for window in window_frame.to_dict("records"):
                evidence = {
                    k: window[k]
                    for k in (
                        "core_start_sample",
                        "core_end_sample",
                        "input_start_sample",
                        "input_end_sample",
                    )
                }
                identity = dict(
                    audio=result["normalized_audio"]["sha256"], window=evidence
                )

                def request():
                    frame = self._process_frame(
                        pd.DataFrame(
                            [dict(window_audio_path=window["window_audio_path"])]
                        ),
                        "window_audio_path",
                        "sound_events",
                    )
                    items = frame["sound_events"].iloc[0]
                    if items is None:
                        raise RuntimeError(
                            "SED failed; cannot treat failure as silence"
                        )
                    return items

                def validate(items):
                    # Reuse must not require a live label-service request.
                    allowed = (
                        set(self.labels)
                        if self.labels is not None
                        else {item["label"] for item in items}
                        if isinstance(items, list)
                        else set()
                    )
                    self._validate_events(
                        items,
                        (evidence["input_end_sample"] - evidence["input_start_sample"])
                        / 16000,
                        allowed,
                    )

                items = progress.run(identity, request, validate)
                windows.append(dict(evidence, events=items))
                events.extend(EventMerger.project_core_window(items, evidence))
            result["annotations"]["sed"] = dict(
                status="valid", items=events, windows=windows
            )
            if self.event_merger is not None:
                result["annotations"]["sed"]["merged_items"] = merge_record_events(
                    result, self.event_merger
                )
            result["routing"] = sed_routing.route_events(
                events,
                result["normalized_audio"]["normalization"]["normalized_frames"],
                16000,
            )
            return result

        return update_records(storage, record_key, detect)
