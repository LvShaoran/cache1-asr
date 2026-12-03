# No resampling or channel conversion: metadata describes the actual input.
# Supported local formats: WAV, FLAC, MP3 (decoder support depends on libsndfile).
# Output is one dictionary column; failed rows retain None.
# Header metadata is not a full-file corruption/decoding check.

from dataflow.utils.speech.audio_metadata import audio_metadata

import pandas as pd

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage


@OPERATOR_REGISTRY.register()
class AudioMetadataEvaluator(OperatorABC):
    def __init__(self):
        self.logger = get_logger()
        self.logger.info(f"Initializing {self.__class__.__name__}...")

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子用于提取音频元数据。它接收本地WAV、FLAC或MP3路径，读取真实音频属性，并将元数据字典保存到数据框中，不改变采样率或声道。\n\n"
                "输入参数:\n"
                "- input_key: 输入音频路径字段名，默认为'segment_audio_path'\n"
                "输出参数:\n"
                "- output_key: 输出元数据字段名，默认为'audio_metadata'\n"
                "- 返回输出字段名，用于后续算子引用\n"
                "- 仅添加一个字典列，包含duration_seconds、sample_rate、channels、file_size_bytes、format、subtype\n"
                "- 保留所有输入行；读取失败的结果为None，原因写入日志\n"
                "- 元数据来自文件头，不代表整段音频已通过损坏检查\n"
            )
        else:
            return (
                "This operator reads actual metadata from local WAV, FLAC, or MP3 audio without "
                "converting it.\n\n"
                "Input Parameters:\n"
                "- input_key: Audio path field, default is 'segment_audio_path'\n"
                "Output Parameters:\n"
                "- output_key: Metadata field, default is 'audio_metadata'\n"
                "- Returns the output field name\n"
                "- Adds one dictionary column with duration_seconds, sample_rate, channels, "
                "file_size_bytes, format, and subtype\n"
                "- Preserves rows; failed reads produce None and a log message\n"
                "- Header metadata does not establish full-file integrity\n"
            )

    def eval(self, dataframe: pd.DataFrame, input_key: str):
        # Missing dependencies should raise rather than label every input invalid.
        import soundfile  # noqa: F401 -- validate dependency even for an empty batch

        self.logger.info("Evaluating audio metadata...")
        scores = []
        for position, source in enumerate(dataframe[input_key].tolist()):
            try:
                scores.append(audio_metadata(source))
            except (OSError, ValueError, RuntimeError) as exc:
                self.logger.warning(f"Unable to evaluate row {position}: {exc}")
                scores.append(None)
        self.logger.info("Audio metadata evaluation complete.")
        return scores

    def run(
        self,
        storage: DataFlowStorage,
        input_key: str = "segment_audio_path",
        output_key: str = "audio_metadata",
    ):
        self.input_key, self.output_key = input_key, output_key
        self.logger.info("Running AudioMetadataEvaluator...")
        dataframe = storage.read("dataframe").copy()
        self.logger.info(f"Loading, number of rows: {len(dataframe)}")
        if input_key not in dataframe.columns:
            if not dataframe.empty:
                raise KeyError(input_key)
            # Empty JSONL has no column schema; allow downstream empty batches.
            dataframe[input_key] = []
        if output_key in dataframe.columns:
            raise ValueError(f"Output column already exists: {output_key}")
        scores = self.eval(dataframe, input_key)
        # Positional assignment preserves arbitrary/duplicate dataframe indices.
        dataframe[output_key] = pd.array(scores, dtype=object)
        output_file = storage.write(dataframe)
        self.logger.info(f"Saving to {output_file}")
        self.logger.info("AudioMetadataEvaluator done")
        return output_key
