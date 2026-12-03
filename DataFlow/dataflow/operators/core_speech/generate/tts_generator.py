# Hyperparameters: system_prompt=""; model, voice and generation settings are
# configured in the injected TTS serving, not in the dataframe.
# Audio is saved with its original encoding/sample rate; no forced 24 kHz.
# Serving contract: generate_from_input(user_inputs, system_prompt) returns
# one {"audio": encoded_bytes, "format": "wav" | "flac" | "mp3"} per input.
# Plain encoded WAV bytes are also accepted. Raw PCM, URLs, Base64 and textual
# answers must be converted by a serving adapter before returning to this operator.

from io import BytesIO
from pathlib import Path
from typing import List, Protocol, Union
from uuid import uuid4

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage


class TTSServingProtocol(Protocol):
    """Same calling convention as LLMServingABC, with encoded audio outputs.

    Text-only LLMServingABC implementations cannot synthesize speech merely
    by changing the prompt. Supply an audio-generating serving adapter.
    """

    def generate_from_input(
        self, user_inputs: List[str], system_prompt: str
    ) -> List[Union[bytes, dict]]: ...


@OPERATOR_REGISTRY.register()
class TTSGenerator(OperatorABC):
    def __init__(
        self,
        tts_serving: TTSServingProtocol,
        output_dir: str = "./tts_audio",
        system_prompt: str = "",
    ):
        self.logger = get_logger()
        self.tts_serving = tts_serving
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.system_prompt = system_prompt
        self.logger.info(f"Initializing {self.__class__.__name__}...")

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子用于将文本合成为音频。它接收文本，调用TTS服务，将返回的音频字节保存为本地文件，并将音频路径保存到数据框中。\n\n"
                "输入参数:\n"
                "- tts_serving: 支持generate_from_input的音频生成服务；返回逐条音频字节及格式\n"
                "- output_dir: 合成音频目录，默认为'./tts_audio'\n"
                "- system_prompt: 系统提示词，默认为空字符串\n"
                "- input_key: 输入文本字段名，默认为'text'\n"
                "输出参数:\n"
                "- output_key: 输出音频路径字段名，默认为'tts_audio_path'\n"
                "- 返回输出字段名，用于后续算子引用\n"
                "- 仅添加合成音频路径列，保留原生采样率；无效输入或音频记录日志并跳过\n"
                "- 支持WAV/FLAC/MP3编码字节；具体模型及API由serving适配器配置\n"
            )
        else:
            return (
                "This operator synthesizes text through a TTS service, saves audio bytes locally, "
                "and stores paths.\n\n"
                "Input Parameters:\n"
                "- tts_serving: Audio-generating service implementing generate_from_input; returns "
                "encoded audio and format per input\n"
                "- output_dir: Audio output directory, default is './tts_audio'\n"
                "- system_prompt: System instruction, default is an empty string\n"
                "- input_key: Text field, default is 'text'\n"
                "Output Parameters:\n"
                "- output_key: Audio path field, default is 'tts_audio_path'\n"
                "- Returns the output field name; adds only audio paths and preserves native sample"
                " rates\n"
                "- Supports WAV/FLAC/MP3 bytes; logs and skips invalid inputs/audio\n"
                "- Model/API configuration belongs to the serving adapter; batch errors raise\n"
            )

    def _save_audio(self, result) -> str:
        import soundfile as sf

        if isinstance(result, dict):
            audio, audio_format = result.get("audio"), result.get("format")
        else:
            audio, audio_format = result, "wav"
        if not isinstance(audio, (bytes, bytearray)) or not audio:
            raise ValueError("TTS serving must return nonempty encoded audio bytes")
        if not isinstance(audio_format, str) or audio_format.lower() not in {"wav", "flac", "mp3"}:
            raise ValueError("TTS audio format must be wav, flac, or mp3")
        audio_format = audio_format.lower()
        # Read header only, preserving the service's actual waveform and sample rate.
        info = sf.info(BytesIO(audio))
        expected = {
            "wav": {"WAV", "WAVEX", "RF64"},
            "flac": {"FLAC"},
            "mp3": {"MP3", "MPEG-1/2 AUDIO"},
        }
        if info.frames <= 0 or info.format.upper() not in expected[audio_format]:
            raise ValueError("Empty audio or encoded format does not match the declared format")
        destination = self.output_dir / f"{uuid4().hex}.{audio_format}"
        try:
            with destination.open("xb") as audio_file:
                audio_file.write(audio)
        except FileExistsError:
            raise
        except OSError:
            destination.unlink(missing_ok=True)
            raise
        return str(destination)

    def run(
        self, storage: DataFlowStorage, input_key: str = "text", output_key: str = "tts_audio_path"
    ):
        self.input_key, self.output_key = input_key, output_key
        self.logger.info("Running TTSGenerator...")
        dataframe = storage.read("dataframe")
        self.logger.info(f"Loading, number of rows: {len(dataframe)}")
        if input_key not in dataframe.columns:
            if not dataframe.empty:
                raise KeyError(input_key)
            # Empty JSONL has no column schema; allow downstream empty batches.
            dataframe[input_key] = []
        if output_key in dataframe.columns:
            raise ValueError(f"Output column already exists: {output_key}")
        # Check the decoder dependency before making a potentially paid request.
        import soundfile

        self.output_dir.mkdir(parents=True, exist_ok=True)
        positions, inputs = [], []
        for position, text in enumerate(dataframe[input_key].tolist()):
            if isinstance(text, str) and text.strip():
                positions.append(position)
                inputs.append(text)
            else:
                self.logger.warning(f"Skipping row {position}: empty or invalid text")
        try:
            results = (
                self.tts_serving.generate_from_input(
                    user_inputs=inputs, system_prompt=self.system_prompt
                )
                if inputs
                else []
            )
        except Exception as exc:
            self.logger.error(f"TTS service failed: {exc}")
            raise
        if not isinstance(results, (list, tuple)) or len(results) != len(positions):
            raise RuntimeError("TTS response count does not match input count")
        valid_positions, outputs = [], []
        for position, result in zip(positions, results):
            try:
                path = self._save_audio(result)
                valid_positions.append(position)
                outputs.append(path)
            except (OSError, ValueError, RuntimeError) as exc:
                self.logger.warning(f"Skipping row {position}: {exc}")
        dataframe = dataframe.iloc[valid_positions].copy()
        dataframe[output_key] = outputs
        output_file = storage.write(dataframe)
        self.logger.info(f"Saving {len(outputs)} audio paths to {output_file}")
        self.logger.info("TTSGenerator done")
        return output_key
