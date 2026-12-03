"""Deterministic diagnostics for suspicious ASR output."""

from collections import Counter
import math
from numbers import Real
import re
import unicodedata

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage


_MISSING = object()


@OPERATOR_REGISTRY.register()
class ASRQualityEvaluator(OperatorABC):
    """Flag transcription anomalies without changing or filtering samples.

    This evaluator deliberately does not decide whether a transcript is correct.
    It identifies output that is worth reviewing, such as an empty response,
    implausible character rate or repeated n-grams. Optional forced-alignment
    diagnostics report malformed times without repairing them. They must not be
    used for overlapping diarization intervals.
    """

    def __init__(
        self,
        max_chars_per_second: float = 40.0,
        max_transcript_chars: int = 10000,
        repeat_ngram_size: int = 3,
        repetition_ratio_threshold: float = 0.25,
        max_ngram_occurrences: int = 4,
        require_alignment: bool = False,
    ):
        self.max_chars_per_second = self._positive_float(
            max_chars_per_second, "max_chars_per_second"
        )
        if (
            isinstance(max_transcript_chars, bool)
            or not isinstance(max_transcript_chars, int)
            or max_transcript_chars < 1
        ):
            raise ValueError("max_transcript_chars must be a positive integer")
        self.max_transcript_chars = int(max_transcript_chars)
        if (
            isinstance(repeat_ngram_size, bool)
            or not isinstance(repeat_ngram_size, int)
            or repeat_ngram_size < 1
        ):
            raise ValueError("repeat_ngram_size must be a positive integer")
        self.repeat_ngram_size = int(repeat_ngram_size)
        self.repetition_ratio_threshold = self._unit_interval(
            repetition_ratio_threshold, "repetition_ratio_threshold"
        )
        if (
            isinstance(max_ngram_occurrences, bool)
            or not isinstance(max_ngram_occurrences, int)
            or max_ngram_occurrences < 2
        ):
            raise ValueError("max_ngram_occurrences must be an integer >= 2")
        self.max_ngram_occurrences = int(max_ngram_occurrences)
        if not isinstance(require_alignment, bool):
            raise ValueError("require_alignment must be a boolean")
        self.require_alignment = require_alignment
        self.logger = get_logger()
        self.logger.info(f"Initializing {self.__class__.__name__}...")

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子对 ASR 转写进行确定性异常诊断，标记空文本、异常长度、重复及可选对齐问题，不判定转写是否正确。\n\n"
                "输入参数:\n"
                "- max_chars_per_second: 最大字母数字字符速率 (默认: 40.0)\n"
                "- max_transcript_chars: 原始文本长度上限 (默认: 10000)\n"
                "- repeat_ngram_size: 重复 n-gram 的长度 (默认: 3)\n"
                "- repetition_ratio_threshold: 重复比例阈值 (默认: 0.25)\n"
                "- max_ngram_occurrences: 单个 n-gram 次数阈值，与比例阈值同时满足才标记 (默认: 4)\n"
                "- require_alignment: 是否将缺少对齐标记为异常 (默认: False)\n"
                "- input_transcript_key: 转写文本字段 (默认: 'transcript')\n"
                "- input_duration_key: 正有限音频时长字段，单位秒 (默认: 'duration_seconds')\n"
                "- input_alignment_key: 对齐列表字段，None 表示不读取对齐 (默认: None)\n"
                "- policy: 'diagnostic' 完整诊断或 'benchmark' 异常长度标记 (默认: 'diagnostic')\n"
                "- input_language_key: benchmark 策略使用的语言字段 (默认: 'language')\n"
                "输出参数:\n"
                "- output_key: 诊断结果字段 (默认: 'asr_quality')，返回该字段名\n"
                "- diagnostic 策略输出含 status、flags、字符速率、重复指标、alignment_status 的字典；benchmark 策略输出布尔标记\n"
                "- 字符速率按 NFKC 字母数字计算；重复比例为 (总 n-gram 数 - 不同 n-gram 数) / 总数，短文本为 None\n"
                "- 保留所有行及原文；不自动过滤、重试或修复时间戳，阈值为待校准的启发式规则\n"
            )
        else:
            return (
                "This operator diagnoses empty text, abnormal length, repetition and optional "
                "alignment issues without judging transcription correctness.\n\n"
                "Input Parameters:\n"
                "- max_chars_per_second: Maximum alphanumeric character rate (default: 40.0)\n"
                "- max_transcript_chars: Maximum raw transcript length (default: 10000)\n"
                "- repeat_ngram_size: Repetition n-gram size (default: 3)\n"
                "- repetition_ratio_threshold: Repeated n-gram ratio threshold (default: 0.25)\n"
                "- max_ngram_occurrences: Occurrence threshold; both repetition thresholds must be "
                "met (default: 4)\n"
                "- require_alignment: Flag missing alignment (default: False)\n"
                "- input_transcript_key: Transcript field (default: 'transcript')\n"
                "- input_duration_key: Positive finite duration in seconds (default: 'duration_seconds')\n"
                "- input_alignment_key: Alignment list field; None skips alignment input (default: None)\n"
                "- policy: 'diagnostic' for full diagnostics or 'benchmark' for an abnormal-length "
                "flag (default: 'diagnostic')\n"
                "- input_language_key: Language field used by the benchmark policy (default: 'language')\n"
                "Output Parameters:\n"
                "- output_key: Diagnostic result field (default: 'asr_quality'); returns this field"
                " name\n"
                "- The diagnostic policy outputs status, flags, character rate, repetition metrics "
                "and alignment_status; benchmark outputs a boolean flag\n"
                "- Character rate counts NFKC alphanumerics; repetition ratio is (total - unique "
                "n-grams) / total, or None for short text\n"
                "- Preserves rows/text without filtering, retrying or repairing timestamps; "
                "thresholds are uncalibrated heuristics\n"
            )

    @staticmethod
    def _positive_float(value, name):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be a finite positive number")
        return float(value)

    @staticmethod
    def _unit_interval(value, name):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{name} must be a finite number in [0, 1]")
        return float(value)

    @staticmethod
    def _duration(value):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
        ):
            return None, "invalid_duration"
        value = float(value)
        if value <= 0:
            return None, "invalid_duration"
        return value, None

    @staticmethod
    def _units(text):
        """CJK characters and other-language words; ignore punctuation/case.

        Tokenization stays the same when spaces are inserted into Chinese.
        This is a repetition heuristic, not linguistic word segmentation.
        """
        normalized = unicodedata.normalize("NFKC", text).casefold()
        normalized = re.sub(
            r"([\u3400-\u9fff\U00020000-\U0003134f\u3040-\u30ff\uac00-\ud7af])",
            r" \1 ",
            normalized,
        )
        return re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)

    def _repetition(self, text):
        units = self._units(text)
        size = self.repeat_ngram_size
        if len(units) < size:
            return None, 0
        ngrams = [tuple(units[i : i + size]) for i in range(len(units) - size + 1)]
        counts = Counter(ngrams)
        repeated = sum(count - 1 for count in counts.values() if count > 1)
        return repeated / len(ngrams), max(counts.values(), default=0)

    @staticmethod
    def _alignment_check(alignment, duration, transcript_nonempty):
        if alignment is _MISSING:
            return "unavailable", []
        if alignment is None:
            return "missing", ["alignment_missing"] if transcript_nonempty else []
        if not isinstance(alignment, (list, tuple)):
            return "invalid", ["alignment_not_list"]
        if not alignment:
            return "empty", ["alignment_empty"] if transcript_nonempty else []
        flags, previous_end = [], 0.0
        for item in alignment:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("text"), str)
                or not item["text"].strip()
            ):
                flags.append("alignment_unit_invalid")
                continue
            start, end = item.get("start_seconds"), item.get("end_seconds")
            if any(
                isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
                for v in (start, end)
            ):
                flags.append("alignment_timestamp_nonfinite")
                continue
            start, end = float(start), float(end)
            if (
                start < 0
                or end < 0
                or start > end
                or (duration is not None and end > duration)
            ):
                flags.append("alignment_timestamp_out_of_bounds")
            if start < previous_end:
                flags.append("alignment_timestamp_unordered_or_overlapping")
            previous_end = max(previous_end, end)
        return (
            "invalid"
            if flags
            else ("valid" if duration is not None else "bounds_unchecked")
        ), sorted(set(flags))

    def evaluate_row(self, transcript, duration_value=_MISSING, alignment=_MISSING):
        flags = []
        if not isinstance(transcript, str):
            return {
                "status": "invalid",
                "flags": ["transcript_not_string"],
                "char_count": None,
                "duration_seconds": None,
                "chars_per_second": None,
                "repeated_ngram_ratio": None,
                "max_ngram_count": None,
                "alignment_status": "unavailable",
            }

        text = transcript.strip()
        char_count = sum(char.isalnum() for char in unicodedata.normalize("NFKC", text))
        if not char_count:
            flags.append("empty_transcript")
        if len(transcript) > self.max_transcript_chars:
            flags.append("transcript_too_long")

        duration, duration_error = self._duration(duration_value)
        if duration_error:
            flags.append(duration_error)
        chars_per_second = char_count / duration if duration else None
        if (
            chars_per_second is not None
            and chars_per_second > self.max_chars_per_second
        ):
            flags.append("chars_per_second_too_high")

        repetition_ratio, max_ngram_count = self._repetition(text)
        if repetition_ratio is not None and (
            repetition_ratio >= self.repetition_ratio_threshold
            and max_ngram_count >= self.max_ngram_occurrences
        ):
            flags.append("repeated_ngram")

        alignment_status, alignment_flags = self._alignment_check(
            alignment, duration, bool(text)
        )
        flags.extend(alignment_flags)
        if self.require_alignment and alignment_status in {
            "unavailable",
            "missing",
            "empty",
        }:
            flags.append("alignment_required")

        return {
            "status": "invalid" if duration_error else ("suspect" if flags else "ok"),
            "flags": sorted(set(flags)),
            "char_count": char_count,
            "duration_seconds": duration,
            "chars_per_second": chars_per_second,
            "repeated_ngram_ratio": repetition_ratio,
            "max_ngram_count": max_ngram_count,
            "alignment_status": alignment_status,
        }

    def run(
        self,
        storage: DataFlowStorage,
        input_transcript_key: str = "transcript",
        input_duration_key: str = "duration_seconds",
        input_alignment_key: str = None,
        output_key: str = "asr_quality",
        policy: str = "diagnostic",
        input_language_key: str = "language",
    ):
        self.logger.info(f"Running {self.__class__.__name__}...")
        if policy not in ("diagnostic", "benchmark"):
            raise ValueError("Unknown quality policy")
        input_keys = [input_transcript_key, input_duration_key]
        if policy == "benchmark":
            input_keys.append(input_language_key)
        elif input_alignment_key is not None:
            input_keys.append(input_alignment_key)
        if any(
            not isinstance(key, str) or not key.strip()
            for key in [*input_keys, output_key]
        ):
            raise ValueError("Column names must be nonempty strings")
        if input_transcript_key == input_duration_key:
            raise ValueError("Transcript and duration columns must be distinct")
        if output_key in input_keys:
            raise ValueError("Output column must be distinct from input columns")

        dataframe = storage.read("dataframe").copy()
        if output_key in dataframe.columns:
            raise ValueError(f"Output column already exists: {output_key}")
        for key in input_keys:
            if key not in dataframe.columns:
                if not dataframe.empty:
                    raise KeyError(key)
                dataframe[key] = []

        if policy == "benchmark":
            dataframe[output_key] = [
                self.benchmark_flag(
                    row[input_transcript_key],
                    row[input_duration_key],
                    row[input_language_key],
                )
                for row in dataframe.to_dict("records")
            ]
        else:
            results = []
            for position, (_, row) in enumerate(dataframe.iterrows()):
                alignment = (
                    row[input_alignment_key]
                    if input_alignment_key is not None
                    else _MISSING
                )
                result = self.evaluate_row(
                    row[input_transcript_key], row[input_duration_key], alignment
                )
                if result["status"] != "ok":
                    self.logger.warning(
                        "ASR quality row %d flagged: %s", position, result["flags"]
                    )
                results.append(result)
            dataframe[output_key] = pd.array(results, dtype=object)
        output_file = storage.write(dataframe)
        self.logger.info("Saved ASR quality results to %s", output_file)
        return output_key

    @staticmethod
    def benchmark_flag(text, seconds, language):
        from dataflow.utils.speech.asr import abnormal_transcript

        return abnormal_transcript(text, seconds, language)
