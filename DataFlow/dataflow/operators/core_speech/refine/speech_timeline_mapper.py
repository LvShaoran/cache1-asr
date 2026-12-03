"""Optional postprocessing of pipeline coordinates; no audio/model calls."""

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.speech.timeline import map_result, validate_mode
from dataflow.utils.storage import DataFlowStorage


@OPERATOR_REGISTRY.register()
class SpeechTimelineMapper(OperatorABC):
    """Add source coordinates while retaining the original recording result."""

    def __init__(self, mode="all"):
        self.logger = get_logger()
        self.logger.info(f"Initializing {self.__class__.__name__}...")
        self.mode = validate_mode(mode)

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子根据显式来源映射补充源文件或会话坐标，同时保留录音局部时间。\n\n"
                "输入参数:\n"
                "- mode: all/auto/off 映射模式 (默认: 'all')；should_run 可判断是否需要该阶段\n"
                "- input_key: 包含 source_record 的录音结果字段 (默认: 'speech_result')\n"
                "输出参数:\n"
                "- output_key: 映射后的录音结果字段 (默认: 'mapped_speech_result')，返回该字段名\n"
                "- 保留输入结果，不重裁音频或重跑模型；无效 source_mapping 报错\n"
            )
        else:
            return (
                "This operator adds source-file or session coordinates using explicit source "
                "mappings while preserving local recording times.\n\n"
                "Input Parameters:\n"
                "- mode: all/auto/off mapping mode (default: 'all'); should_run checks whether the "
                "stage is needed\n"
                "- input_key: Recording result field containing source_record (default: "
                "'speech_result')\n"
                "Output Parameters:\n"
                "- output_key: Mapped recording result field (default: 'mapped_speech_result'); "
                "returns this field name\n"
                "- Preserves input results without audio cropping or model calls; invalid "
                "source_mapping raises\n"
            )

    def map_record(self, result):
        return map_result(result, mode=self.mode)

    def should_run(self, storage: DataFlowStorage, input_key="speech_result"):
        """Let the pipeline skip a no-op stage without writing another snapshot."""
        if self.mode == "off":
            return False
        frame = storage.read("dataframe")
        if input_key not in frame:
            raise KeyError(input_key)
        needed = self.mode == "all"
        for result in frame[input_key]:
            if not isinstance(result, dict) or not isinstance(result.get("source_record"), dict):
                raise ValueError("Expected a pipeline recording with source_record")
            # An explicitly supplied but invalid mapping must reach validation.
            needed |= "source_mapping" in result["source_record"]
        return needed

    def run(
        self, storage: DataFlowStorage, input_key="speech_result", output_key="mapped_speech_result"
    ):
        self.logger.info(f"Running {self.__class__.__name__}...")
        for key in (input_key, output_key):
            if not isinstance(key, str) or not key.strip():
                raise ValueError("Input and output keys must be nonempty strings")
        frame = storage.read("dataframe").copy()
        if input_key not in frame:
            raise KeyError(input_key)
        if output_key in frame:
            raise ValueError(f"Output column already exists: {output_key}")
        # Validate every row before writing. map_record never modifies input dicts.
        mapped = [self.map_record(value) for value in frame[input_key].tolist()]
        frame[output_key] = pd.array(mapped, dtype=object)
        storage.write(frame)
        return output_key
