"""Generate ASR data with optional alignment, speakers, filtering and translation.

Edit parameters at their use sites in __init__, then run this file.
Complete scores remain before filtering; each recording/channel row is kept or dropped.
"""
import math
import os
from copy import deepcopy
from numbers import Real
from pathlib import Path

import pandas as pd

from dataflow.operators.core_speech import (
    BenchmarkErrorRateEvaluator,
    SoundEventDetectionGenerator,
    SpeakerDiarizationGenerator,
    Speech2TextGenerator,
    SpeechForcedAlignmentGenerator,
    SpeechInputPreparer,
    SpeechSegmentGenerator,
    SpeechTimelineMapper,
)
from dataflow.operators.core_text import GeneralFilter, PromptedGenerator
from dataflow.operators.translation import TranslationQualityEvaluator
from dataflow.prompts.core_speech import TranscriptSmoothingPrompt
from dataflow.serving.api_asr_serving import APIASRServing
from dataflow.serving.api_diarization_serving import APIDiarizationServing
from dataflow.serving.api_forced_aligner_serving import APIForcedAlignerServing
from dataflow.serving.api_llm_serving_request import APILLMServing_request
from dataflow.serving.api_sed_serving import APISEDServing
from dataflow.utils.speech.smoothing import (
    apply_smoothing_responses,
    prepare_smoothing_batches,
)
from dataflow.utils.speech.translation import (
    apply_recording_translations,
    prepare_recording_translations,
)
from dataflow.utils.storage import DummyStorage, FileStorage
from dataflow.utils.translation import TranslationConfig, apply_translation_responses


class ASRGeneratePipeline:
    def __init__(self, base_dir: str | Path | None = None):
        """Configure paths relative to base_dir, or this script's directory."""
        base = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent
        self.resume = False  # True: continue the SAME input/config in the SAME output directory.
        self.out = base / "outputs" / "asr_generate"
        self.storage = FileStorage(
            first_entry_file_name=str(base / "inputs" / "asr_generate.jsonl"),
            cache_path=str(self.out / "steps"),
            file_name_prefix="speech",
            cache_type="jsonl",
            preserve_json_types=True,
        )

        # Optional stages: edit these switches for this run.
        enable_sed = False
        enable_alignment = False
        enable_diarization = False
        enable_filter = True
        enable_translation = True
        evaluate_translation = False
        enable_smoothing = False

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

        # Alignment service: independent of diarization.
        self.alignment_serving = None
        if enable_alignment:
            self.alignment_serving = APIForcedAlignerServing(
                api_url=os.environ.get("DF_ALIGNMENT_API_URL", ""),
            )

        # Diarization service: independent of alignment.
        self.diarization_serving = None
        if enable_diarization:
            self.diarization_serving = APIDiarizationServing(
                api_url=os.environ.get("DF_DIARIZATION_API_URL", ""),
            )

        # Translation service
        self.translation_serving = None
        if enable_translation:
            self.translation_serving = APILLMServing_request(
                api_url=os.environ["DF_RAG_LLM_API_URL"],
                key_name_of_api_key=os.environ.get(
                    "DF_RAG_LLM_KEY_ENV", "DF_RAG_LLM_API_KEY"
                ),
                model_name="gpt-5.6-sol",
                temperature=0.0,
                max_workers=1,
                max_retries=1,
                max_completion_tokens=2048,
                reasoning_effort="low",
            )

        # Optional independent reading-version service.
        self.smoothing_serving = None
        if enable_smoothing:
            self.smoothing_serving = APILLMServing_request(
                api_url=os.environ["DF_RAG_LLM_API_URL"],
                key_name_of_api_key=os.environ.get("DF_RAG_LLM_KEY_ENV", "DF_RAG_LLM_API_KEY"),
                model_name="gpt-5.6-sol", max_workers=1, max_retries=1,
            )
        self.smoothing = None
        self.smoothing_prompt = TranscriptSmoothingPrompt()
        self.smoothing_batch_size = 8
        if enable_smoothing:
            self.smoothing = PromptedGenerator(
                llm_serving=self.smoothing_serving,
                system_prompt=self.smoothing_prompt.build_system_prompt(),
            )

        # Step 1: Prepare inputs and normalize audio.
        self.prepare = SpeechInputPreparer(
            output_dir=self.out,
            channel_mode="select",
            channel_indices=[0],
            recognition_scope={"mode": "full_audio"},  # None: use the input task's scope.
            segmentation="preserve",  # "preserve" or "pauses".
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

        # Step 5: Align ASR text with audio (optional).
        self.aligner = None
        if enable_alignment:
            self.aligner = SpeechForcedAlignmentGenerator(
                alignment_serving=self.alignment_serving,
                language="zh",
            )

        # Step 6: Annotate speaker intervals (optional).
        self.diarization = None
        if enable_diarization:
            self.diarization = SpeakerDiarizationGenerator(
                serving=self.diarization_serving,
                num_speakers=None,
            )

        # Step 7: Compute CER/WER when reference evaluation is enabled.
        self.scorer = BenchmarkErrorRateEvaluator(
            tokenizer_cache_dir=str(self.out / "tokenizer_cache"),
        )

        # Step 8: Filter whole recording/channel rows by their stored total score.
        # This does not group separate tracks of the same meeting.
        self.filter = None
        if enable_filter:
            metric = "cer"  # "cer" or "wer"; choose explicitly for this batch.
            score_variant = "normalized"  # "basic" or "normalized".
            max_error_rate = 0.05  # Inclusive upper bound; calibrate for the data.

            def keep_recording(result):
                if result["input_protocol"]["evaluation"] == "none":
                    return True
                scores = result["scores"]
                if scores is None:
                    raise ValueError(
                        "Reference evaluation requires recording scores before filtering"
                    )
                rate = scores[score_variant][metric]["rate"]
                return (
                    isinstance(rate, Real)
                    and not isinstance(rate, bool)
                    and math.isfinite(rate)
                    and 0 <= rate <= max_error_rate
                )

            self.filter = GeneralFilter(
                filter_rules=[
                    lambda dataframe: (
                        pd.Series(False, index=dataframe.index, dtype=bool)
                        if dataframe.empty
                        else dataframe["speech_result"].map(keep_recording).astype(bool)
                    ),
                ],
            )

        # Step 9: Translate retained ASR text (optional).
        self.translation = None
        if enable_translation:
            self.translation_config = TranslationConfig(
                direction="zh-en",
                model_revision="gpt-5.6-sol-low-config-v1",
                batch_size=1,
                model_name=getattr(self.translation_serving, "model_name", None),
            )
            self.translation = PromptedGenerator(
                llm_serving=self.translation_serving,
                system_prompt=self.translation_config.system_prompt,
                json_schema=None,
            )

        # Step 10: Evaluate translations with matching references (optional).
        self.translation_evaluator = None
        if enable_translation and evaluate_translation:
            self.translation_evaluator = TranslationQualityEvaluator()

        # Step 11: Map timestamps back to source audio when needed.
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

        # Step 5: Align ASR text with audio (optional).
        if self.aligner:
            self.aligner.run(
                storage=self.storage.step(),
                input_record_key="speech_result",
                output_clip_dir=self.out / "alignment_clips",
            )

        # Step 6: Annotate speaker intervals (optional).
        if self.diarization:
            self.diarization.run(
                storage=self.storage.step(),
                input_record_key="speech_result",
            )

        # Step 7: Compute CER/WER when reference evaluation is enabled.
        self.scorer.run(
            storage=self.storage.step(),
            input_record_key="speech_result",
        )

        # Step 8: Keep or drop whole recording/channel rows (optional).
        if self.filter:
            filter_storage = self.storage.step()
            self.filter.run(
                storage=filter_storage,
            )
            # Advance the returned storage copy, leaving the pipeline step unchanged.
            filtered_storage = filter_storage.step()
            if filtered_storage.read("dataframe").empty:
                self.result_key = "speech_result"
                return filtered_storage

        # Step 9: Translate retained ASR text (optional).
        if self.translation:
            translation_storage = self.storage.step()
            frame = translation_storage.read("dataframe").copy()
            frame["speech_result"] = frame["speech_result"].map(deepcopy)
            tasks = prepare_recording_translations(frame, self.translation_config)
            for task in tasks:
                for batch in task.plan.batches:
                    batch_storage = DummyStorage()
                    batch_storage.set_data(batch.frame)
                    output_key = self.translation.run(
                        storage=batch_storage,
                        input_key="translation_input",
                        output_key="translation_response",
                    )
                    if output_key is None:
                        raise RuntimeError("Translation generation failed")
                    apply_translation_responses(
                        task.plan, batch,
                        batch_storage.read("dataframe")[output_key].tolist(),
                    )
            apply_recording_translations(tasks)
            translation_storage.write(frame)

        # Step 10: Evaluate translations with matching references (optional).
        if self.translation_evaluator:
            self.translation_evaluator.run(
                storage=self.storage.step(),
                input_record_key="speech_result",
                output_summary_path=self.out / "translation_summary.json",
            )

        # Optional reading transcript, separate from scoring/alignment/translation text.
        if self.smoothing:
            smoothing_storage = self.storage.step()
            frame = smoothing_storage.read("dataframe").copy()
            # DataFrame.copy() alone shares nested dicts with the preceding stage.
            frame["speech_result"] = frame["speech_result"].map(deepcopy)
            batches = prepare_smoothing_batches(
                frame, self.smoothing_prompt, batch_size=self.smoothing_batch_size,
            )
            for batch in batches:
                batch_storage = DummyStorage()
                batch_storage.set_data(batch.frame)
                output_key = self.smoothing.run(
                    storage=batch_storage,
                    input_key="smoothing_input",
                    output_key="smoothing_response",
                )
                if output_key is None:
                    raise RuntimeError("Transcript smoothing generation failed")
                apply_smoothing_responses(
                    batch, batch_storage.read("dataframe")[output_key].tolist(),
                )
            # Batches use memory only; persist one stage after all requests succeed.
            smoothing_storage.write(frame)

        # Step 11: Map timestamps back to source audio when needed.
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
    model = ASRGeneratePipeline()
    model.forward()
