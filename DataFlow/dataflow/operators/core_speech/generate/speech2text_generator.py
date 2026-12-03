import math

from dataflow import get_logger
from dataflow.core import LLMServingABC, OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.speech.asr import (
    abnormal_transcript,
    transcribe_batch,
    transcribe_one,
)
from dataflow.utils.storage import DataFlowStorage


@OPERATOR_REGISTRY.register()
class Speech2TextGenerator(OperatorABC):
    """Transcribe flat audio inputs or prepared recording segments."""

    def __init__(
        self,
        llm_serving: LLMServingABC,
        system_prompt: str = "You are a helpful assistant",
        *,
        validate_inputs: bool = False,
        keep_empty_transcripts: bool = True,
        strict: bool = False,
        repetition_penalty: float = 1.1,
        retry_serving=None,
        retry_on_abnormal: bool = False,
    ):
        if not callable(getattr(llm_serving, "generate_from_input", None)):
            raise ValueError("ASR serving must provide generate_from_input")
        if not isinstance(keep_empty_transcripts, bool):
            raise ValueError("keep_empty_transcripts must be boolean")
        if (
            isinstance(repetition_penalty, bool)
            or not isinstance(repetition_penalty, (int, float))
            or not math.isfinite(repetition_penalty)
            or repetition_penalty <= 0
        ):
            raise ValueError("repetition_penalty must be finite and positive")
        if not isinstance(retry_on_abnormal, bool):
            raise ValueError("retry_on_abnormal must be boolean")
        if not isinstance(validate_inputs, bool):
            raise ValueError("validate_inputs must be boolean")
        if not isinstance(strict, bool):
            raise ValueError("strict must be boolean")
        self.validate_inputs = validate_inputs
        self.retry_on_abnormal = retry_on_abnormal
        self.repetition_penalty = repetition_penalty
        factory = getattr(llm_serving, "for_retry", None)
        self.retry_serving = (
            retry_serving
            if retry_serving is not None
            else (
                factory(repetition_penalty)
                if retry_on_abnormal and callable(factory)
                else llm_serving
            )
        )
        self.keep_empty_transcripts = keep_empty_transcripts
        self.strict = strict
        self.logger = get_logger()
        self.llm_serving = llm_serving
        self.system_prompt = system_prompt
        self.logger.info(f"Initializing {self.__class__.__name__}...")

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子调用支持音频输入的服务，将语音转写为文本；可选输入校验、异常重试及录音片段处理。\n\n"
                "输入参数:\n"
                "- llm_serving: 支持音频输入的 LLMServingABC 服务对象\n"
                "- system_prompt: 系统提示词，默认 'You are a helpful assistant'\n"
                "- input_key: 平铺音频字段名，默认 'raw_content'；默认原样传递路径、URL 等服务支持的输入\n"
                "- validate_inputs: 默认 False；启用平铺字段、输出冲突、输入和响应校验\n"
                "- keep_empty_transcripts: 默认 True，保留空转写以计算删除错误\n"
                "- strict: 默认 False；无效输入或结果报错，否则记录日志并跳过\n"
                "- retry_on_abnormal: 默认 False；开启后异常过长最多重试一次，平铺模式需 input_language_key\n"
                "- repetition_penalty/retry_serving: 重试惩罚系数（默认 1.1）或显式重试服务\n"
                "- input_record_key: 可选录音结构字段；指定后逐个处理 segments\n"
                "- output_transport_dir/progress_dir/resume: 可选短音频补零、进度目录与续跑\n"
                "输出参数:\n"
                "- output_key: 平铺转写字段名，默认 'generated_content'，返回该字段名\n"
                "- 默认保留全部行并允许覆盖输出列；启用校验、严格模式、丢弃空转写或重试后使用增强平铺检查\n"
                "- 录音模式返回 input_record_key，在 segments 内保存转写及重试记录\n"
            )
        else:
            return (
                "This operator transcribes audio with optional validation, abnormal-length retry "
                "and recording-segment processing.\n\n"
                "Input Parameters:\n"
                "- llm_serving: Audio-capable LLMServingABC service\n"
                "- system_prompt: System instruction, default 'You are a helpful assistant'\n"
                "- input_key: Flat audio field, default 'raw_content'; supported inputs such as paths "
                "and URLs are passed through by default\n"
                "- validate_inputs: False by default; enables flat field, output collision, input "
                "and response checks\n"
                "- keep_empty_transcripts: True by default, preserving deletion errors for evaluation\n"
                "- strict: False by default; raises on invalid inputs/results instead of logging "
                "and skipping them\n"
                "- retry_on_abnormal: False by default; retries excessive length at most once; "
                "flat mode requires input_language_key\n"
                "- repetition_penalty/retry_serving: Retry penalty (default 1.1) or explicit retry service\n"
                "- input_record_key: Optional prepared recording field; processes its segments\n"
                "- output_transport_dir/progress_dir/resume: Optional short-audio padding, progress and resume\n"
                "Output Parameters:\n"
                "- output_key: Flat transcript field, default 'generated_content'; returns this key\n"
                "- Defaults preserve every row and allow output overwrite; validation, strict mode, "
                "discarding empty transcripts or retry enables enhanced flat checks\n"
                "- Recording mode returns input_record_key and stores transcripts/retry evidence in segments\n"
            )

    def run(
        self,
        storage: DataFlowStorage,
        input_key: str = "raw_content",
        output_key: str = "generated_content",
        input_record_key=None,
        retry_serving=None,
        output_transport_dir=None,
        progress_dir=None,
        resume=False,
        input_language_key="language",
    ):
        self.logger.info(f"Running {self.__class__.__name__}...")
        if input_record_key is not None:
            return self._recordings(
                storage,
                input_record_key,
                retry_serving,
                output_transport_dir,
                progress_dir,
                resume,
            )
        self.input_key, self.output_key = input_key, output_key
        dataframe = storage.read("dataframe")
        self.logger.info(f"Loading, number of rows: {len(dataframe)}")
        # Preserve the original operator's default contract, including empty batches,
        # missing inputs, serving-supported non-string inputs and output overwrite.
        if not (
            self.validate_inputs
            or self.strict
            or not self.keep_empty_transcripts
            or self.retry_on_abnormal
        ):
            llm_inputs = [row.get(input_key, "") for _, row in dataframe.iterrows()]
            transcriptions = self.llm_serving.generate_from_input(
                user_inputs=llm_inputs, system_prompt=self.system_prompt
            )
            dataframe[output_key] = transcriptions
            output_file = storage.write(dataframe)
            self.logger.info(f"Saving to {output_file}")
            return output_key

        for name, value in (("input_key", input_key), ("output_key", output_key)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if input_key == output_key:
            raise ValueError("Input and output columns must be different")
        if input_key not in dataframe.columns:
            if not dataframe.empty:
                raise KeyError(input_key)
            # Empty JSONL has no column schema; allow downstream empty batches.
            dataframe[input_key] = []
        if output_key in dataframe.columns:
            raise ValueError(f"Output column already exists: {output_key}")
        positions, llm_inputs = [], []
        for position, value in enumerate(dataframe[input_key].tolist()):
            if isinstance(value, str) and value.strip():
                positions.append(position)
                llm_inputs.append(value)
            else:
                if self.strict:
                    raise ValueError(f"Invalid ASR audio path at row {position}")
                self.logger.warning(
                    f"Skipping row {position}: empty or invalid audio path"
                )
        try:
            transcriptions = transcribe_batch(
                self.llm_serving, llm_inputs, self.system_prompt
            )
        except Exception as exc:
            self.logger.error(f"ASR service failed: {exc}")
            raise
        if not isinstance(transcriptions, (list, tuple)) or len(transcriptions) != len(
            positions
        ):
            raise RuntimeError("ASR response count does not match input count")
        retry_info = {}
        if self.retry_on_abnormal:
            from dataflow.utils.speech.audio_metadata import audio_metadata

            for index, (position, path, text) in enumerate(
                zip(positions, llm_inputs, transcriptions)
            ):
                if not isinstance(text, str):
                    continue
                row = dataframe.iloc[position]
                language = row.get(input_language_key)
                # Legacy flat callers may omit language. Their behavior stays unchanged;
                # configured TTS supplies language and therefore uses the same check as recordings.
                if not isinstance(language, str) or not language.strip():
                    continue
                normalization = row.get("normalization")
                metadata = row.get("audio_metadata")
                if isinstance(normalization, dict):
                    seconds = (
                        normalization["normalized_frames"]
                        / normalization["normalized_sample_rate"]
                    )
                elif isinstance(metadata, dict):
                    seconds = metadata["duration_seconds"]
                else:
                    seconds = audio_metadata(path)["duration_seconds"]
                flagged = abnormal_transcript(text, seconds, language)
                selected = (
                    transcribe_one(self.retry_serving, path, self.system_prompt)
                    if flagged
                    else text
                )
                transcriptions = list(transcriptions)
                transcriptions[index] = selected
                if flagged:
                    retry_info[position] = dict(
                        default_transcript=text,
                        retry_transcript=selected,
                        retry_triggered=True,
                        default_flagged=True,
                        selected_flagged=abnormal_transcript(
                            selected, seconds, language
                        ),
                    )
        valid_positions, outputs = [], []
        for position, text in zip(positions, transcriptions):
            if isinstance(text, str) and (text.strip() or self.keep_empty_transcripts):
                valid_positions.append(position)
                outputs.append(text)
            else:
                if self.strict:
                    raise ValueError(f"Invalid ASR transcript at row {position}")
                self.logger.warning(
                    f"Skipping row {position}: empty or invalid transcript"
                )
        dataframe = dataframe.iloc[valid_positions].copy()
        dataframe[output_key] = outputs
        if retry_info:
            if "asr_retry" in dataframe:
                raise ValueError("Output column already exists: asr_retry")
            dataframe["asr_retry"] = [retry_info.get(i) for i in valid_positions]
        output_file = storage.write(dataframe)
        self.logger.info(f"Saving {len(outputs)} transcripts to {output_file}")
        self.logger.info("Speech2TextGenerator done")
        return output_key

    def _recordings(
        self,
        storage,
        record_key,
        retry_serving,
        transport_dir,
        progress_dir=None,
        resume=False,
    ):
        from dataflow.utils.speech.benchmark import file_hash
        from dataflow.utils.speech.stage_support import (
            SpeechProgress,
            resume_stage,
            transport_audio,
            update_records,
        )

        if resume_stage(storage, record_key, "asr", resume):
            return record_key
        progress = SpeechProgress(progress_dir, resume)
        retry_service = (
            retry_serving if retry_serving is not None else self.retry_serving
        )

        def recognize(result):
            for segment in result["segments"]:
                path = segment["audio_path"]
                if transport_dir is not None:
                    path = transport_audio(path, transport_dir)
                    if segment["duration_seconds"] < 0.1:
                        segment["asr_transport"] = dict(
                            path=path,
                            sha256=file_hash(path),
                            source_seconds=segment["duration_seconds"],
                            input_seconds=0.5,
                            added_trailing_silence_seconds=0.5
                            - segment["duration_seconds"],
                        )
                identity = dict(
                    audio=file_hash(path) if progress_dir is not None else path,
                    dataset=result.get("dataset"),
                    language=result["language"],
                    segment_id=segment["segment_id"],
                    start_sample=segment.get("start_sample"),
                    end_sample=segment.get("end_sample"),
                    duration_seconds=segment["duration_seconds"],
                    recording_id=result.get("recording_id"),
                )

                def attempt(serving, name):
                    def validate(text):
                        if not isinstance(text, str):
                            raise ValueError("Saved ASR response must be a string")

                    return progress.run(
                        dict(identity, attempt=name),
                        lambda: transcribe_one(serving, path, self.system_prompt),
                        validate,
                    )

                default = attempt(self.llm_serving, "initial")
                flagged = abnormal_transcript(
                    default, segment["duration_seconds"], result["language"]
                )
                selected, retried = default, None
                if flagged and self.retry_on_abnormal:
                    selected = retried = attempt(retry_service, "retry")
                    selected_flagged = abnormal_transcript(
                        selected, segment["duration_seconds"], result["language"]
                    )
                else:
                    selected_flagged = flagged
                segment.update(
                    transcript=selected,
                    default_transcript=default,
                    retry_transcript=retried,
                    retry_triggered=retried is not None,
                    default_flagged=flagged,
                    selected_flagged=selected_flagged,
                    asr_alignment=dict(status="not_run_disabled", items=None),
                )
            for ref in result["references"]:
                ref["reference_alignment"] = dict(status="not_run_disabled", items=None)
            return result

        return update_records(storage, record_key, recognize)
