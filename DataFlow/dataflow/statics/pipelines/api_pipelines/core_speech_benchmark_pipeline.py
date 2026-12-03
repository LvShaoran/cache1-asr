"""Benchmark ASR with explicit operators; see test/core_speech/README.md for inputs and services."""
import os
from pathlib import Path

from dataflow.operators.core_speech import (
    BenchmarkErrorRateEvaluator,
    SoundEventDetectionGenerator,
    Speech2TextGenerator,
    SpeechInputPreparer,
    SpeechSegmentGenerator,
    SpeechTimelineMapper,
)
from dataflow.serving.api_asr_serving import APIASRServing
from dataflow.serving.api_sed_serving import APISEDServing
from dataflow.utils.storage import FileStorage


class SpeechBenchmarkPipeline:
    def __init__(self, base_dir: str | Path | None = None):
        """Configure paths relative to base_dir, or this script's directory."""
        base = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent
        self.resume = False  # True: continue the SAME input/config in the SAME output directory.
        self.out = base / "outputs" / "benchmark"
        self.storage = FileStorage(
            first_entry_file_name=str(base / "inputs" / "benchmark.jsonl"),
            cache_path=str(self.out / "steps"),
            file_name_prefix="speech",
            cache_type="jsonl",
            preserve_json_types=True,
        )

        # Optional stages: edit this switch for this run.
        enable_sed = False

        # ASR service
        self.asr_serving = APIASRServing(
            api_url=os.environ.get("DF_ASR_API_URL", ""),
            key_name_of_api_key="DF_ASR_API_KEY",
            model_name="gpt-4o-mini-transcribe",
            response_protocol="plain",
            language="zh",
        )
        self.asr_serving.session.trust_env = False

        # SED service
        self.sed_serving = None
        if enable_sed:
            self.sed_serving = APISEDServing(
                api_url=os.environ.get(
                    "DF_SED_API_URL", "http://127.0.0.1:8015/v1/audio/events"
                ),
            )
            self.sed_serving.session.trust_env = False

        # Step 1: Prepare inputs and normalize audio.
        self.prepare = SpeechInputPreparer(
            output_dir=self.out,
            channel_mode="mix",
            channel_indices=None,
            recognition_scope={"mode": "full_audio"},  # None: use the input task's scope.
            segmentation="pauses",  # "preserve" or "pauses".
            evaluation="reference",  # "reference": score the batch; "none": skip scores.
        )

        # Step 2: Detect sound events (optional).
        self.sed = None
        if enable_sed:
            self.sed = SoundEventDetectionGenerator(
                serving=self.sed_serving,
                threshold=0.3,
            )

        # Step 3: Split audio into ASR segments.
        self.segment = SpeechSegmentGenerator(
            output_dir=self.out / "clips",
            backend="silero",
        )

        # Step 4: Transcribe segments.
        self.asr = Speech2TextGenerator(
            llm_serving=self.asr_serving,
            system_prompt="",
            validate_inputs=True,
            keep_empty_transcripts=True,
            strict=True,
            repetition_penalty=1.1,
            retry_on_abnormal=True,
        )

        # Step 5: Compute CER/WER against references.
        self.scorer = BenchmarkErrorRateEvaluator(
            tokenizer_cache_dir=str(self.out / "tokenizer_cache"),
        )

        # Step 6: Map timestamps back to source audio when needed.
        self.mapper = SpeechTimelineMapper(
            mode="auto",
        )

    def forward(self):
        resume = getattr(self, "resume", False)
        self.out.mkdir(parents=True, exist_ok=resume)

        # Step 1: Prepare inputs and normalize audio.
        self.prepare.run(
            storage=self.storage.step(),
            resume=resume,
        )

        # Step 2: Detect sound events (optional).
        if self.sed:
            self.sed.run(
                storage=self.storage.step(),
                input_record_key="speech_result",
                output_window_dir=self.out / "sed_windows",
                progress_dir=self.out / "progress" / "sed",
                resume=resume,
            )

        # Step 3: Split audio into ASR segments.
        self.segment.run(
            storage=self.storage.step(),
            progress_dir=self.out / "progress" / "segment",
            resume=resume,
        )

        # Step 4: Transcribe segments.
        self.asr.run(
            storage=self.storage.step(),
            input_record_key="speech_result",
            output_transport_dir=self.out / "asr_transport",  # Pad very short ASR inputs.
            progress_dir=self.out / "progress" / "asr",
            resume=resume,
        )

        # Step 5: Compute CER/WER against references.
        self.scorer.run(
            storage=self.storage.step(),
            input_record_key="speech_result",
        )

        # Step 6: Map timestamps back to source audio when needed.
        result_storage = self.storage.step()
        self.result_key = "speech_result"
        if self.mapper.should_run(result_storage):
            self.result_key = self.mapper.run(
                storage=result_storage,
                input_key="speech_result",
                output_key="mapped_speech_result",
            )
            result_storage = self.storage.step()

        return result_storage


if __name__ == "__main__":
    model = SpeechBenchmarkPipeline()
    model.forward()
