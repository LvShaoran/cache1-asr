"""Unified final ASR segmentation and contextual window generation."""

import numpy as np
from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.speech import sed_routing
from dataflow.utils.speech.vad import VoiceActivityDetector
from dataflow.utils.speech.stage_support import (
    update_records,
    write_clip,
    SpeechProgress,
    resume_stage,
    validate_record_result,
)
from dataflow.utils.speech.windows import AudioWindowSplitter
from dataflow.utils.speech.segmentation import VADSplitter, scope_segments
from dataflow import get_logger


@OPERATOR_REGISTRY.register()
class SpeechSegmentGenerator(OperatorABC):
    """Unified final ASR segmentation and contextual window generation."""

    def __init__(
        self,
        output_dir,
        backend="silero",
        mode=None,
        window_seconds=100,
        context_seconds=10,
        hop_seconds=None,
    ):
        if mode not in (None, "preserve", "pauses", "window", "vad"):
            raise ValueError("Unknown segmentation mode")
        self.logger = get_logger()
        self.logger.info(f"Initializing {self.__class__.__name__}...")
        self.hop_seconds = window_seconds if hop_seconds is None else hop_seconds
        self.backend = backend
        self.output_dir = output_dir
        self.mode = mode
        self.detector = VoiceActivityDetector(backend=backend, speech_pad_ms=0)
        self.window_seconds, self.context_seconds = window_seconds, context_seconds
        self.window_splitter = (
            AudioWindowSplitter(
                output_dir,
                window_seconds,
                self.hop_seconds,
                context_seconds=context_seconds,
            )
            if mode == "window"
            else None
        )

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子统一处理录音范围切分及平铺音频的窗口/VAD 切分，保留可追溯的片段边界。\n\n"
                "输入参数:\n"
                "- output_dir: 片段音频输出目录，必填\n"
                "- backend: VAD 后端 (默认: 'silero')\n"
                "- mode: preserve 保留范围、pauses 按停顿切分、vad 只保留语音、window 分窗；None 使用录音协议 (默认: None)\n"
                "- window_seconds/context_seconds/hop_seconds: 窗口时长/上下文/步长，单位秒 (默认: 100/10/None)；步长"
                " None 时使用窗口时长\n"
                "- input_record_key: 录音字段，平铺 VAD 使用 None (默认: 'speech_result')\n"
                "- input_key: 平铺音频路径字段 (默认: 'normalized_audio_path')\n"
                "- progress_dir/resume: 录音模式的片段进度及恢复开关 (默认: None/False)\n"
                "- input_source_id_key: 普通 window 的可选录音 ID 输入字段，None 使用音频哈希\n"
                "输出参数:\n"
                "- output_source_audio_id_key/output_window_id_key: 普通 window 的来源/窗口 ID 输出列，None 使用 source_audio_id/window_id\n"
                "- output_start_key/output_end_key: 普通 window 的秒级边界输出列，None 使用 window_start_seconds/window_end_seconds\n"
                "- 自定义窗口字段仅用于 context_seconds=None 的 window 模式；上下文模式保留 core/input 样本边界\n"
                "- output_key: 平铺输出路径字段；None 时 window 使用 'window_audio_path'、vad 使用 "
                "'segment_audio_path'\n"
                "- 录音模式更新 segments、VAD 及路由范围，返回 input_record_key；平铺模式一片段一行，返回 output_key\n"
                "- pauses 保留范围内静音，vad 仅保留语音；不将两种边界视为等价\n"
            )
        else:
            return (
                "This operator segments recording scopes or flat audio using window/VAD modes while"
                " preserving traceable boundaries.\n\n"
                "Input Parameters:\n"
                "- output_dir: Required directory for segment audio\n"
                "- backend: VAD backend (default: 'silero')\n"
                "- mode: preserve scopes, pauses-based cuts, speech-only vad, or window; None uses "
                "the recording protocol (default: None)\n"
                "- window_seconds/context_seconds/hop_seconds: Window/context/hop in seconds "
                "(default: 100/10/None); a None hop uses window_seconds\n"
                "- input_record_key: Recording field; use None for flat VAD (default: 'speech_result')\n"
                "- input_key: Flat audio path field (default: 'normalized_audio_path')\n"
                "- progress_dir/resume: Recording-mode progress directory and resume switch "
                "(default: None/False)\n"
                "- input_source_id_key: Optional source ID input for plain windows; None uses the audio hash\n"
                "Output Parameters:\n"
                "- output_source_audio_id_key/output_window_id_key: Plain-window output IDs; None uses source_audio_id/window_id\n"
                "- output_start_key/output_end_key: Plain-window output times; None uses window_start_seconds/window_end_seconds\n"
                "- Custom window fields require window mode with context_seconds=None; context windows keep core/input sample bounds\n"
                "- output_key: Flat path field; None resolves to 'window_audio_path' for window or "
                "'segment_audio_path' for vad\n"
                "- Recording mode updates segments, VAD and routed scopes and returns input_record_key; "
                "flat mode emits segment rows and returns output_key\n"
                "- pauses preserves silence within scopes; vad keeps speech only, with different "
                "boundaries\n"
            )

    def run(
        self,
        storage: DataFlowStorage,
        input_record_key="speech_result",
        input_key="normalized_audio_path",
        progress_dir=None,
        resume=False,
        output_key=None,
        *,
        input_source_id_key=None,
        output_source_audio_id_key=None,
        output_window_id_key=None,
        output_start_key=None,
        output_end_key=None,
    ):
        self.logger.info(f"Running {self.__class__.__name__}...")
        window_fields = (
            input_source_id_key,
            output_source_audio_id_key,
            output_window_id_key,
            output_start_key,
            output_end_key,
        )
        configured_window_fields = any(value is not None for value in window_fields)
        if self.mode == "window":
            if (
                self.window_splitter.context_seconds is not None
                and configured_window_fields
            ):
                raise ValueError("Custom window fields require context_seconds=None")
            output_key = output_key or "window_audio_path"
            frame = self.window_splitter.process(
                storage.read("dataframe"),
                input_key=input_key,
                output_key=output_key,
                source_id_key=input_source_id_key,
                source_audio_id_key=(
                    "source_audio_id"
                    if output_source_audio_id_key is None
                    else output_source_audio_id_key
                ),
                window_id_key="window_id"
                if output_window_id_key is None
                else output_window_id_key,
                start_key="window_start_seconds"
                if output_start_key is None
                else output_start_key,
                end_key="window_end_seconds"
                if output_end_key is None
                else output_end_key,
            )
            storage.write(frame)
            return output_key
        if configured_window_fields:
            raise ValueError("Window field options require mode='window'")
        if self.mode == "vad" and input_record_key is None:
            output_key = output_key or "segment_audio_path"
            frame = VADSplitter(self.output_dir, self.backend).process(
                storage.read("dataframe"), input_key=input_key, output_key=output_key
            )
            storage.write(frame)
            return output_key
        if resume_stage(storage, input_record_key, "segment", resume):
            return input_record_key
        progress = SpeechProgress(progress_dir, resume)

        def segment(result):
            self.detector.prepare()
            norm = result["normalized_audio"]
            sr, pcm = self.detector.read_wav(norm["path"])
            waveform = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
            vad = self.detector.detect(norm["path"], pcm, sr)
            scopes = result["scopes"]
            active = (
                sed_routing.asr_scopes(result["routing"], scopes)
                if "routing" in result
                else scopes
            )
            segments = []
            mode = self.mode or result["input_protocol"]["segmentation"]
            for a, b in active:
                spans = scope_segments(
                    waveform, vad, a, b, sr, mode, routed="routing" in result
                )
                for lo, hi, reason in spans:
                    sid = f"segment_{len(segments):06d}"
                    segments.append(
                        dict(
                            id=sid,
                            segment_id=sid,
                            start_sample=a + lo,
                            end_sample=a + hi,
                            end_reason=reason,
                            duration_seconds=(hi - lo) / sr,
                            audio_path=write_clip(
                                pcm, norm["sha256"], a + lo, a + hi, self.output_dir
                            ),
                        )
                    )
            result.update(
                segments=segments,
                vad_sample_intervals=[list(x) for x in vad],
                speech_ratio=sum(b - a for a, b in vad) / len(waveform),
            )
            if "routing" in result:
                result["asr_scopes"] = [list(x) for x in active]
                result["skipped_intervals"] = [
                    dict(
                        r,
                        start_sample=max(a, r["start_sample"]),
                        end_sample=min(b, r["end_sample"]),
                    )
                    for a, b in scopes
                    for r in result["routing"]["timeline"]
                    if r["route"] != "asr"
                    and r["start_sample"] < b
                    and r["end_sample"] > a
                ]
                if mode != "vad" and sum(
                    s["end_sample"] - s["start_sample"]
                    for s in segments + result["skipped_intervals"]
                ) != sum(b - a for a, b in scopes):
                    raise ValueError("Segmentation does not cover the requested scopes")
            return result

        def restore_or_segment(result):
            # The incoming record identifies the audio, task, scopes and SED routing.
            # Copy the identity before segment() adds output fields to the record.
            from copy import deepcopy

            identity = deepcopy(result)
            return progress.run(
                identity,
                lambda: segment(result),
                lambda value: validate_record_result(value, "segment"),
            )

        return update_records(storage, input_record_key, restore_or_segment)
