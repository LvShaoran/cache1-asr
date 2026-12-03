"""Normalize audio while retaining explicit source/channel metadata."""

from pathlib import Path
from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage
from dataflow.utils.speech.audio_normalization import AudioNormalizer


@OPERATOR_REGISTRY.register()
class AudioFormatNormalizer(OperatorABC):
    """Normalize audio while retaining explicit source/channel metadata."""

    VERSION = AudioNormalizer.VERSION

    def __init__(
        self,
        output_dir="./normalized_audio",
        *,
        channel_mode="select",
        channel_indices=None,
        on_error="skip",
    ):
        self.logger = get_logger()
        self.logger.info(f"Initializing {self.__class__.__name__}...")
        self.normalizer = AudioNormalizer(
            output_dir,
            channel_mode=channel_mode,
            channel_indices=channel_indices,
            on_error=on_error,
        )

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子用 FFmpeg/ffprobe 将本地 WAV/FLAC/MP3 规范化为 16 kHz 单声道 PCM16 WAV，保留来源和声道信息。\n\n"
                "输入参数:\n"
                "- output_dir: 规范化音频目录 (默认: './normalized_audio')\n"
                "- channel_mode: select/all/mix 声道策略 (默认: 'select')\n"
                "- channel_indices: select 模式下的声道列表，None 使用 [0]；all/mix 不接受列表 (默认: None)\n"
                "- on_error: skip 记录并跳过失败行，raise 抛出异常 (默认: 'skip')\n"
                "- input_key: 本地音频路径字段 (默认: 'audio_path')\n"
                "- input_channel_config_key: 可选逐行 {mode, indices} 配置字段 (默认: None)\n"
                "输出参数:\n"
                "- output_key: 规范化音频路径字段 (默认: 'normalized_audio_path')，返回该字段名\n"
                "- output_metadata_key: 来源、声道、帧数和哈希元数据字段 (默认: 'normalization')\n"
                "- 多声道选择按声道展开为行；mix 使用 FFmpeg 布局权重整文件混音，保留源文件\n"
                "- 不裁剪、不推断说话人、不跨文件混音或分配参考；TTS 音质评估使用原生合成音频\n"
            )
        else:
            return (
                "This operator uses FFmpeg/ffprobe to normalize local WAV/FLAC/MP3 to 16 kHz mono "
                "PCM16 WAV, preserving source and channel metadata.\n\n"
                "Input Parameters:\n"
                "- output_dir: Normalized audio directory (default: './normalized_audio')\n"
                "- channel_mode: select/all/mix channel policy (default: 'select')\n"
                "- channel_indices: Channels for select; None uses [0]; all/mix reject indices "
                "(default: None)\n"
                "- on_error: skip logs and skips failed rows; raise aborts (default: 'skip')\n"
                "- input_key: Local audio path field (default: 'audio_path')\n"
                "- input_channel_config_key: Optional per-row {mode, indices} configuration field "
                "(default: None)\n"
                "Output Parameters:\n"
                "- output_key: Normalized audio path field (default: 'normalized_audio_path'); "
                "returns this field name\n"
                "- output_metadata_key: Source, channel, frame count and hash metadata field (default: "
                "'normalization')\n"
                "- Selected channels expand into rows; mix uses FFmpeg layout weights over the full"
                " file; source files are retained\n"
                "- No cropping, speaker inference, cross-file mixing or reference assignment; TTS "
                "quality evaluation uses native synthesis audio\n"
            )

    @property
    def output_dir(self):
        return self.normalizer.output_dir

    @property
    def config(self):
        return self.normalizer.config

    def run(
        self,
        storage: DataFlowStorage,
        input_key="audio_path",
        output_key="normalized_audio_path",
        *,
        output_metadata_key="normalization",
        input_channel_config_key=None,
    ):
        self.logger.info(f"Running {self.__class__.__name__}...")
        self.input_key, self.output_key = input_key, output_key
        frame = self.normalizer.process(
            storage.read("dataframe"),
            input_key,
            output_key,
            metadata_key=output_metadata_key,
            channel_config_key=input_channel_config_key,
        )
        try:
            storage.write(frame)
        except BaseException:
            for path in frame[output_key]:
                Path(path).unlink(missing_ok=True)
            raise
        return output_key
