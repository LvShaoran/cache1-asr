"""Annotate complete recordings with anonymous, possibly overlapping speakers."""

from numbers import Integral
from typing import Optional, Protocol

import pandas as pd

from dataflow import get_logger
from dataflow.utils.speech.diarization import DiarizationProcessor
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage


class DiarizationServingProtocol(Protocol):
    """Diarization service contract.

    ``diarize`` returns one segment list (or ``None`` for an individual
    failure) per input path. Service/protocol failures affecting the whole
    request must raise instead.
    """

    def diarize(
        self, audio_paths, num_speakers=None, min_speakers=None, max_speakers=None
    ) -> list[Optional[list]]: ...


def _speaker_count(value, name):
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer or None")
    return int(value)


@OPERATOR_REGISTRY.register()
class SpeakerDiarizationGenerator(OperatorABC):
    """Run diarization once per complete recording and preserve input rows."""

    def __init__(
        self,
        serving: DiarizationServingProtocol,
        num_speakers: int = None,
        min_speakers: int = None,
        max_speakers: int = None,
        batch_size: int = 1,
        boundary_tolerance_seconds: float = 0.25,
    ):
        if not callable(getattr(serving, "diarize", None)):
            raise TypeError("serving must implement diarize(audio_paths, ...)")
        self.num_speakers = _speaker_count(num_speakers, "num_speakers")
        self.min_speakers = _speaker_count(min_speakers, "min_speakers")
        self.max_speakers = _speaker_count(max_speakers, "max_speakers")
        if self.num_speakers is not None and (
            self.min_speakers is not None or self.max_speakers is not None
        ):
            raise ValueError("num_speakers cannot be combined with min/max_speakers")
        if (
            self.min_speakers is not None
            and self.max_speakers is not None
            and self.min_speakers > self.max_speakers
        ):
            raise ValueError("min_speakers cannot exceed max_speakers")
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, Integral)
            or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer")
        self.boundary_tolerance_seconds = self._validate_tolerance(
            boundary_tolerance_seconds
        )
        self.serving = serving
        self.batch_size = int(batch_size)
        self.logger = get_logger()
        self.logger.info(f"Initializing {self.__class__.__name__}...")

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子对整段录音进行说话人分离，生成匿名说话人及其时间区间。\n\n"
                "输入参数:\n"
                "- serving: 实现diarize(audio_paths, num_speakers, min_speakers, max_speakers)的服务\n"
                "- num_speakers: 已知说话人数，默认None；与人数范围参数不能同时使用\n"
                "- min_speakers/max_speakers: 自动估计人数时的可选范围，须为正整数且下限不大于上限\n"
                "- batch_size: 每次提交的最大录音数，默认1；每条录音仍作为完整音频处理\n"
                "- boundary_tolerance_seconds: 非负有限边界容差，默认0.25秒；0禁用修剪，但仍丢弃坏区间\n"
                "- input_audio_key: 整段音频路径列，默认'normalized_audio_path'\n"
                "输出参数:\n"
                "- output_key: 输出列，默认'speaker_segments'\n"
                "- 返回output_key；保留原行原列，一行输入对应一行输出\n"
                "- 每项含speaker_id、start_seconds、end_seconds；speaker_id为单条录音内的匿名编号\n"
                "- 时间相对输入整段音频起点，单位秒；允许不同说话人的区间重叠\n"
                "- 不推断姓名、性别或跨录音身份，也不依赖transcript/ASR\n"
                "- 校验说话人编号、有限时间、起止顺序及音频时长边界；容差内边界会修剪到[0,音频时长]\n"
                "- 容差外的单个坏区间会丢弃并记录日志；只要仍有有效区间就保留本条录音结果；全部区间均无效时输出None\n"
                "- 成功但未发现区间输出[]，不等于确认静音；单条音频无效或结果无效输出None并记录日志\n"
                "- 服务不可达、请求配置错误、整体协议错误或返回数量不匹配抛出异常，不写入本步结果\n"
                "- 输出列已存在时报错；本算子不做跨窗口处理或词语归属，后续由alignment关联\n"
                "- 录音模式: 指定 input_record_key，使用 normalized_audio，写入 annotations.diarization 及片段的 "
                "speaker_attribution，返回 input_record_key；不做词级说话人归属。\n"
            )
        else:
            return (
                "Diarize each complete recording and produce anonymous speaker intervals.\n\n"
                "Input Parameters:\n"
                "- serving: service implementing diarize(audio_paths, num_speakers, min_speakers, "
                "max_speakers)\n"
                "- num_speakers: known positive speaker count, default None; mutually exclusive "
                "with bounds\n"
                "- min_speakers/max_speakers: optional positive bounds for automatic estimation\n"
                "- batch_size: maximum recordings per request, default 1; each recording remains "
                "complete\n"
                "- boundary_tolerance_seconds: finite nonnegative tolerance, default 0.25s; 0 "
                "disables clipping, not filtering\n"
                "- input_audio_key: complete local recording path, default 'normalized_audio_path'\n"
                "Output Parameters:\n"
                "- output_key: output column, default 'speaker_segments'\n"
                "- Returns output_key; preserves rows/columns with one segment list per input row\n"
                "- Each segment has speaker_id, start_seconds and end_seconds; IDs are anonymous "
                "per recording\n"
                "- Times are relative to the complete input recording; overlapping speakers are "
                "retained\n"
                "- Does not infer names, gender or cross-recording identity and does not require a "
                "transcript\n"
                "- Validates IDs, finite ordered times and recording bounds; small boundary errors "
                "are clipped\n"
                "- Drops individual intervals outside the tolerance and logs them; keeps other "
                "valid intervals; all-invalid results become None\n"
                "- [] means successful diarization without intervals, not proven silence; invalid "
                "rows/results get None\n"
                "- Global service/configuration/protocol/count errors raise without writing; output"
                " collisions raise\n"
                "- No cross-window merge or word attribution; alignment can associate words later\n"
                "- Recording mode: set input_record_key to use normalized_audio, write "
                "annotations.diarization and segment speaker_attribution, and return input_record_key; no"
                " word-level attribution.\n"
            )

    _validate_tolerance = staticmethod(DiarizationProcessor._validate_tolerance)
    _sanitize_segments = staticmethod(DiarizationProcessor._sanitize_segments)
    _validate_segments = staticmethod(DiarizationProcessor._validate_segments)

    def run(
        self,
        storage: DataFlowStorage,
        input_audio_key: str = "normalized_audio_path",
        output_key: str = "speaker_segments",
        input_record_key=None,
    ):
        self.logger.info(f"Running {self.__class__.__name__}...")
        if input_record_key is not None:
            from dataflow.utils.speech.stage_support import update_records

            def annotate(result):
                frame = self._process_frame(
                    pd.DataFrame([dict(audio=result["normalized_audio"]["path"])]),
                    "audio",
                    "speaker_segments",
                )
                items = frame["speaker_segments"].iloc[0]
                if items is None:
                    raise RuntimeError("Diarization failed for a speech recording")
                result["annotations"]["diarization"] = dict(
                    status="valid",
                    items=items,
                    time_base="normalized_input_seconds",
                    input_scope="full_normalized_file",
                    use="annotation_only",
                    speaker_namespace=dict(
                        dataset=result["dataset"], recording_id=result["recording_id"]
                    ),
                    cross_record_speaker_identity=False,
                )
                rate = result["normalized_audio"]["normalization"][
                    "normalized_sample_rate"
                ]
                for segment in result["segments"]:
                    start, end = (
                        segment["start_sample"] / rate,
                        segment["end_sample"] / rate,
                    )
                    candidates = sorted(
                        {
                            v["speaker_id"]
                            for v in items
                            if v["start_seconds"] < end and v["end_seconds"] > start
                        }
                    )
                    # Overlap alone cannot establish one speaker for the whole clip.
                    complete = [
                        v["speaker_id"]
                        for v in items
                        if v["start_seconds"] <= start and v["end_seconds"] >= end
                    ]
                    segment["speaker_attribution"] = dict(
                        speaker_ids=candidates,
                        speaker_id=candidates[0]
                        if len(candidates) == 1 and candidates[0] in complete
                        else None,
                        time_base="normalized_input_seconds",
                    )
                return result

            return update_records(storage, input_record_key, annotate)
        frame = self._process_frame(
            storage.read("dataframe"), input_audio_key, output_key
        )
        storage.write(frame)
        return output_key

    def _process_frame(self, frame, audio_key, output_key):
        processor = DiarizationProcessor(
            self.serving,
            num_speakers=self.num_speakers,
            min_speakers=self.min_speakers,
            max_speakers=self.max_speakers,
            batch_size=self.batch_size,
            boundary_tolerance_seconds=self.boundary_tolerance_seconds,
        )
        return processor.process(frame, audio_key, output_key)
