"""Generate speech and filter by ASR round-trip content consistency.

Edit storage, serving and operator parameters in __init__, then run this file.
Native TTS audio is retained; ASR uses a separate 16 kHz copy. CER/WER are not
naturalness or voice-similarity scores. This example is configured for Chinese.
"""
import math
import os
from numbers import Real
from pathlib import Path

import pandas as pd

from dataflow.operators.core_speech import (
    AudioFormatNormalizer,
    AudioMetadataEvaluator,
    BenchmarkErrorRateEvaluator,
    Speech2TextGenerator,
    TTSGenerator,
)
from dataflow.operators.core_text import GeneralFilter
from dataflow.serving.api_asr_serving import APIASRServing
from dataflow.serving.api_tts_serving import APITTSServing
from dataflow.utils.storage import FileStorage


class TextToSpeechPipeline:
    def __init__(self, base_dir: str | Path | None = None):
        """Configure paths relative to base_dir, or this script's directory."""
        base = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent
        self.out = base / "outputs" / "tts"
        self.storage = FileStorage(
            first_entry_file_name=str(base / "inputs" / "tts.jsonl"),
            cache_path=str(self.out / "steps"),
            file_name_prefix="tts",
            cache_type="jsonl",
            preserve_json_types=True,
        )

        self.tts_serving = APITTSServing(
            api_url=os.environ.get("DF_TTS_API_URL", "https://api.openai.com/v1/audio/speech"),
            key_name_of_api_key="DF_TTS_API_KEY",
            model_name="zcloud-voice-mini-tts",
            voice="alloy",
            response_format="wav",
            # Optional provider controls; all input rows use these settings.
            # speed=0.75,  # 0.25 to 4.0; omitted uses the provider default.
            # instructions="请用温柔、亲切的语气说话。",
        )
        self.asr_serving = APIASRServing(
            api_url=os.environ.get("DF_ASR_API_URL", "https://api.openai.com/v1/audio/transcriptions"),
            key_name_of_api_key="DF_ASR_API_KEY",
            model_name="gpt-4o-mini-transcribe",
            response_protocol="plain",
            language="zh",
        )

        self.tts = TTSGenerator(
            tts_serving=self.tts_serving,
            output_dir=str(self.out / "tts_audio"),
        )
        self.metadata = AudioMetadataEvaluator()
        self.normalizer = AudioFormatNormalizer(
            output_dir=str(self.out / "asr_audio"),
            channel_mode="mix",
            on_error="raise",
        )
        self.asr = Speech2TextGenerator(
            llm_serving=self.asr_serving,
            system_prompt="",
            validate_inputs=True,
            keep_empty_transcripts=True,
            strict=True,
            retry_on_abnormal=True,
        )
        # Step 5: Use the same basic/normalized CER/WER rules as ASR benchmark.
        self.scorer = BenchmarkErrorRateEvaluator(
            tokenizer_cache_dir=str(self.out / "tokenizer_cache"),
            chinese_script="simplified",
        )
        # Step 6: Filter whole samples using the scores from Step 5.
        # For English, set ASR/input language="en" and choose metric="wer".
        metric = "cer"  # CER and WER thresholds need separate calibration.
        score_variant = "normalized"  # "basic" or "normalized".
        max_error_rate = 0.1  # Inclusive upper bound.

        def keep_sample(scores):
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
                    else dataframe["scores"].map(keep_sample).astype(bool)
                ),
            ],
        )

    def forward(self):
        # Each invocation uses a fresh directory, preserving earlier results.
        if not Path(self.storage.first_entry_file_name).is_file():
            raise FileNotFoundError(self.storage.first_entry_file_name)
        self.out.mkdir(parents=True, exist_ok=False)
        self.tts.run(
            storage=self.storage.step(), input_key="text", output_key="tts_audio_path",
        )
        self.metadata.run(
            storage=self.storage.step(), input_key="tts_audio_path", output_key="audio_metadata",
        )
        self.normalizer.run(
            storage=self.storage.step(), input_key="tts_audio_path", output_key="normalized_audio_path",
        )
        self.asr.run(
            storage=self.storage.step(), input_key="normalized_audio_path", output_key="transcript",
        )
        self.scorer.run(
            storage=self.storage.step(),
            input_reference_key="text",
            input_prediction_key="transcript",
            input_language_key="language",
            output_key="scores",
        )
        self.filter.run(storage=self.storage.step())


if __name__ == "__main__":
    pipeline = TextToSpeechPipeline()
    pipeline.forward()
