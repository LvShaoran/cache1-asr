# Hyperparameters: alignment_serving (required), language=None, batch_size=8,
# end_tolerance_seconds=0.08 (0 restores strict rejection).
# Provide a fixed language or a language_key column; no implicit detection.
# Output: one alignment column; times are relative to the input audio, in seconds.
# Invalid rows/spans retain the row with None. Service/batch failures raise.
# Preserves original transcript; does not correct ASR or infer source offsets.

import math
from numbers import Real
from pathlib import Path
from typing import List, Optional, Protocol

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage


class AlignmentServingProtocol(Protocol):
    """A separate protocol: alignment needs audio, text and language together.

    align returns one list of {text, start_seconds, end_seconds} per sample,
    or None for an individual failure. Global service failures must raise.
    """

    def align(
        self, audio_paths: List[str], texts: List[str], languages: List[str]
    ) -> List[Optional[list]]: ...


@OPERATOR_REGISTRY.register()
class SpeechForcedAlignmentGenerator(OperatorABC):
    def __init__(
        self,
        alignment_serving: AlignmentServingProtocol,
        language: str = None,
        batch_size: int = 8,
        end_tolerance_seconds: float = 0.08,
    ):
        if language is not None and (
            not isinstance(language, str) or not language.strip()
        ):
            raise ValueError("language must be a nonempty string or None")
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer")
        if (
            isinstance(end_tolerance_seconds, bool)
            or not isinstance(end_tolerance_seconds, Real)
            or not math.isfinite(end_tolerance_seconds)
            or end_tolerance_seconds < 0
        ):
            raise ValueError(
                "end_tolerance_seconds must be a finite nonnegative number"
            )
        if not callable(getattr(alignment_serving, "align", None)):
            raise TypeError(
                "alignment_serving must implement align(audio_paths, texts, languages)"
            )
        self.logger = get_logger()
        self.alignment_serving = alignment_serving
        self.language = language.strip() if language is not None else None
        self.batch_size = batch_size
        self.end_tolerance_seconds = float(end_tolerance_seconds)
        self.logger.info(f"Initializing {self.__class__.__name__}...")

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子将音频与已有转写文本强制对齐，生成文本单元的起止时间。\n\n"
                "输入参数:\n"
                "- alignment_serving: 实现align(audio_paths, texts, languages)的对齐服务\n"
                "- language: 固定语言，默认None；须配置固定语言或language_key，不自动识别\n"
                "- batch_size: 每次提交的最大样本数，默认8\n"
                "- end_tolerance_seconds: 仅末词结束时间超尾容差，默认0.08秒；0为严格拒收\n"
                "- input_audio_key: 音频路径列，默认'window_audio_path'，可改为VAD片段路径列\n"
                "- input_text_key: 原始转写列，默认'transcript'\n"
                "- input_language_key: 可选逐行语言列；非空值优先，缺失值回退到固定language\n"
                "输出参数:\n"
                "- output_key: 对齐结果列，默认'alignment'\n"
                "- 返回output_key；保留原行原列，仅新增alignment列表\n"
                "- 每项含text、start_seconds、end_seconds；时间相对输入片段起点，单位秒\n"
                "- 保留模型文本粒度；原transcript不修改，对齐结果可能不包含标点\n"
                "- 校验有限非负时间、起止及单元顺序、音频时长；允许零时长单元，不允许重叠或越界\n"
                "- 仅末词起点在音频内且结束超尾不超过容差时，将结束截到音频末尾；其他异常仍拒收\n"
                "- 被修正末词增加original_end_seconds和end_adjustment，保留原结束时间与修正类型\n"
                "- 无效输入、空转写或单条无效结果输出None并记录日志；整体服务错误或数量不匹配抛出异常\n"
                "- 输出列冲突报错；对齐不纠正转写、不推断原录音偏移\n"
                "- 录音模式: 指定 input_record_key，按共同评分块对齐并写入片段 asr_alignment，返回 input_record_key；output_clip_dir "
                "用于块音频，short_audio_transport 可启用短音频传输补齐。\n"
            )
        else:
            return (
                "This operator aligns an existing transcript to audio and produces timed text "
                "units.\n\n"
                "Input Parameters:\n"
                "- alignment_serving: Implements align(audio_paths, texts, languages)\n"
                "- language: Fixed language, default None; configure this or input_language_key; no "
                "detection\n"
                "- batch_size: Maximum samples per call, default 8\n"
                "- end_tolerance_seconds: Final-unit end overshoot tolerance, default 0.08s; 0 is "
                "strict\n"
                "- input_audio_key: Local audio path column, default 'window_audio_path'; also accepts "
                "VAD paths\n"
                "- input_text_key: Original transcript column, default 'transcript'\n"
                "- input_language_key: Optional per-row language; missing values fall back to fixed "
                "language\n"
                "Output Parameters:\n"
                "- output_key: Alignment output column, default 'alignment'\n"
                "- Returns output_key; preserves rows/columns and adds a list of "
                "text/start_seconds/end_seconds\n"
                "- Times are relative to the input audio in seconds; preserve model units and "
                "original transcript\n"
                "- Validates finite nonnegative times, order and duration; zero-length units "
                "allowed, overlap rejected\n"
                "- Only clamps a final end within tolerance when its start is inside the audio; "
                "other invalid spans are rejected\n"
                "- A clamped unit includes original_end_seconds and end_adjustment for provenance\n"
                "- Invalid rows/results get None with logs; global failures or batch-size "
                "mismatches raise\n"
                "- Rejects output collisions; does not correct ASR text or infer source time "
                "offsets\n"
                "- Recording mode: set input_record_key to align common scoring blocks and write segment "
                "asr_alignment; return input_record_key. output_clip_dir stores block audio; "
                "short_audio_transport optionally pads short requests.\n"
            )

    @staticmethod
    def _validate_alignment(items, duration, end_tolerance_seconds=0.0):
        if not isinstance(items, (list, tuple)) or not items:
            raise ValueError("Missing or empty alignment")
        result, previous_end = [], 0.0
        for index, item in enumerate(items):
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("text"), str)
                or not item["text"].strip()
            ):
                raise ValueError("Alignment unit must contain nonempty text")
            start, end = item.get("start_seconds"), item.get("end_seconds")
            if any(
                isinstance(t, bool) or not isinstance(t, Real) or not math.isfinite(t)
                for t in (start, end)
            ):
                raise ValueError("Alignment times must be finite numbers")
            original_end = end
            # Clamp only the final end; never move starts, fix overlaps, or
            # invent a zero-length unit wholly outside the recording. Compare
            # the summed boundary to avoid subtraction rounding at the limit.
            if (
                index == len(items) - 1
                and 0 <= start < duration < end
                and end_tolerance_seconds > 0
                and end <= duration + end_tolerance_seconds
            ):
                end = duration
            if not 0 <= start <= end <= duration or start < previous_end:
                raise ValueError(
                    "Alignment times are unordered, overlapping or outside the audio"
                )
            unit = {
                "text": item["text"],
                "start_seconds": float(start),
                "end_seconds": float(end),
            }
            if original_end != end:
                unit.update(
                    original_end_seconds=float(original_end),
                    end_adjustment="clamped_to_audio_end",
                )
            result.append(unit)
            previous_end = end
        return result

    def run(
        self,
        storage: DataFlowStorage,
        input_audio_key: str = "window_audio_path",
        input_text_key: str = "transcript",
        input_language_key: str = None,
        output_key: str = "alignment",
        input_record_key=None,
        output_clip_dir=None,
        short_audio_transport=False,
    ):
        self.logger.info(f"Running {self.__class__.__name__}...")
        if input_record_key is not None:
            return self._recordings(
                storage, input_record_key, output_clip_dir, short_audio_transport
            )
        frame = self._process_frame(
            storage.read("dataframe"),
            input_audio_key,
            input_text_key,
            input_language_key,
            output_key,
        )
        storage.write(frame)
        return output_key

    def _process_frame(self, dataframe, audio_key, text_key, language_key, output_key):
        import soundfile as sf

        self.audio_key, self.text_key, self.output_key = audio_key, text_key, output_key
        required = [audio_key, text_key] + (
            [language_key] if language_key is not None else []
        )
        if any(
            not isinstance(key, str) or not key.strip()
            for key in [*required, output_key]
        ):
            raise ValueError("Column names must be nonempty strings")
        if output_key in required:
            raise ValueError("Output column must not replace an input column")
        if self.language is None and language_key is None:
            raise ValueError("Configure a fixed language or a language_key column")
        dataframe = dataframe.copy()
        self.logger.info(
            f"Running SpeechForcedAlignmentGenerator on {len(dataframe)} rows..."
        )
        for key in required:
            if key not in dataframe.columns:
                if not dataframe.empty:
                    raise KeyError(key)
                dataframe[key] = []
        if output_key in dataframe.columns:
            raise ValueError(f"Output column already exists: {output_key}")
        outputs = [None] * len(dataframe)
        for offset in range(0, len(dataframe), self.batch_size):
            positions, paths, texts, languages, durations = [], [], [], [], []
            for position in range(
                offset, min(offset + self.batch_size, len(dataframe))
            ):
                try:
                    row = dataframe.iloc[position]
                    audio, text = row[audio_key], row[text_key]
                    if not isinstance(audio, str) or not audio.strip():
                        raise ValueError("Expected a local audio path")
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("Expected a nonempty transcript")
                    language = (
                        row[language_key] if language_key is not None else self.language
                    )
                    if (
                        language is None
                        or (isinstance(language, str) and not language.strip())
                        or (pd.api.types.is_scalar(language) and pd.isna(language))
                    ):
                        language = self.language
                    if not isinstance(language, str) or not language.strip():
                        raise ValueError("Missing or invalid language")
                    path = Path(audio).expanduser().resolve()
                    info = sf.info(str(path))
                    if info.frames <= 0 or info.samplerate <= 0:
                        raise ValueError("Empty audio")
                    positions.append(position)
                    paths.append(str(path))
                    texts.append(text)
                    languages.append(language.strip())
                    durations.append(info.frames / info.samplerate)
                except (ValueError, TypeError, OSError, RuntimeError) as exc:
                    self.logger.warning(f"Cannot align row {position}: {exc}")
            if not positions:
                continue
            # Service failures deliberately propagate. No dataframe is written until all batches complete.
            results = self.alignment_serving.align(
                audio_paths=paths, texts=texts, languages=languages
            )
            if not isinstance(results, (list, tuple)) or len(results) != len(positions):
                raise RuntimeError(
                    "Alignment response count does not match input count"
                )
            for position, items, duration in zip(positions, results, durations):
                try:
                    outputs[position] = self._validate_alignment(
                        items, duration, self.end_tolerance_seconds
                    )
                    last = outputs[position][-1]
                    if "end_adjustment" in last:
                        self.logger.info(
                            f"Clamped final alignment end for row {position}: "
                            f"{last['original_end_seconds']:.6f}s -> {last['end_seconds']:.6f}s"
                        )
                except (ValueError, TypeError) as exc:
                    self.logger.warning(f"Invalid alignment for row {position}: {exc}")
        dataframe[output_key] = pd.array(outputs, dtype=object)
        return dataframe

    def _recordings(self, storage, record_key, clip_dir, short_audio_transport):
        from dataflow.utils.speech.stage_support import update_records, write_clip
        from dataflow.utils.speech.vad import VoiceActivityDetector

        def align(result):
            norm = result["normalized_audio"]
            sr, pcm = VoiceActivityDetector.read_wav(norm["path"])

            def one(item, text):
                if not text.strip():
                    return dict(status="empty_text", items=[])
                if short_audio_transport and item["end_sample"] - item[
                    "start_sample"
                ] < round(0.1 * sr):
                    return dict(status="not_run_too_short", items=None)
                path = item.get("audio_path") or write_clip(
                    pcm,
                    norm["sha256"],
                    item["start_sample"],
                    item["end_sample"],
                    clip_dir,
                )
                item["audio_path"] = path
                frame = self._process_frame(
                    pd.DataFrame(
                        [dict(audio=path, text=text, language=result["language"])]
                    ),
                    "audio",
                    "text",
                    "language",
                    "alignment",
                )
                items = frame["alignment"].iloc[0]
                return dict(
                    status="valid" if items is not None else "invalid_alignment",
                    items=items,
                )

            for segment in result["segments"]:
                segment["asr_alignment"] = one(segment, segment["transcript"])
            from dataflow.utils.speech.scoring_blocks import build_blocks

            blocks = build_blocks(result)
            eligible = {
                rid
                for b in blocks
                if b["speech_score_eligible"]
                for rid in b["reference_ids"]
            }
            for ref in result["references"]:
                if result["input_protocol"]["evaluation"] == "none":
                    value = dict(status="not_run_evaluation_disabled", items=None)
                elif ref["id"] not in eligible:
                    value = dict(
                        status="not_run_routed_out_or_boundary_crossing", items=None
                    )
                else:
                    value = one(ref, ref["text"])
                ref["reference_alignment"] = value
            return result

        return update_records(storage, record_key, align)
