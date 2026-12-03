"""Build a persistent speech/event RAG index. Edit parameters in __init__."""
import os
from copy import deepcopy
from pathlib import Path

from dataflow.operators.core_speech import (
    SoundEventDetectionGenerator,
    SpeakerDiarizationGenerator,
    Speech2TextGenerator,
    SpeechForcedAlignmentGenerator,
    SpeechInputPreparer,
    SpeechRAGDocumentGenerator,
    SpeechSegmentGenerator,
    TranscriptChunkGenerator,
)
from dataflow.operators.core_text import EmbeddingGenerator, VectorIndexGenerator
from dataflow.serving.api_asr_serving import APIASRServing
from dataflow.serving.api_diarization_serving import APIDiarizationServing
from dataflow.serving.api_forced_aligner_serving import APIForcedAlignerServing
from dataflow.serving.api_sed_serving import APISEDServing
from dataflow.serving.api_text_retrieval_serving import APIEmbeddingServing
from dataflow.utils.speech.retrieval import (
    apply_document_embeddings,
    prepare_embedding_batches,
    prepare_index_frame,
)
from dataflow.utils.storage import DummyStorage, FileStorage


class SpeechRAGBuildPipeline:
    def __init__(self, base_dir: str | Path | None = None):
        """Configure paths relative to base_dir, or this script's directory."""
        base = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent
        self.resume = False  # True: continue the SAME input/config in the SAME output directory.
        self.out = base / "outputs" / "rag_build"
        self.storage = FileStorage(
            first_entry_file_name=str(base / "inputs" / "rag_build.jsonl"),
            cache_path=str(self.out / "steps"),
            file_name_prefix="speech",
            cache_type="jsonl",
            preserve_json_types=True,
        )

        # Optional stages: edit these switches for this run.
        enable_sed = True
        enable_alignment = False
        enable_diarization = False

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

        # Embedding service: use the same model/deployment identity for queries.
        self.embedding_serving = APIEmbeddingServing(
            api_url=os.environ["DF_RAG_EMBED_API_URL"],
            model_name=os.environ["DF_RAG_EMBED_MODEL"],
            key_name_of_api_key=os.environ.get("DF_RAG_EMBED_KEY_ENV") or None,
            input_type=os.environ.get("DF_RAG_EMBED_DOCUMENT_INPUT_TYPE") or None,
        )
        self.embedding_id = os.environ.get("DF_RAG_EMBED_ID") or (
            self.embedding_serving.api_url + "#" + self.embedding_serving.model_name
        )

        # Step 1: Prepare inputs and normalize audio.
        self.prepare = SpeechInputPreparer(
            output_dir=self.out,
            channel_mode="select",
            channel_indices=[0],
            recognition_scope={"mode": "full_audio"},  # None: use the input task's scope.
            segmentation="pauses",  # "preserve" or "pauses".
            evaluation="none",  # "reference": score the batch; "none": skip scores.
        )
        # Step 2: Detect sound events (optional).
        self.sed = None
        if enable_sed:
            self.sed = SoundEventDetectionGenerator(
                serving=self.sed_serving,
                threshold=0.3,
                merge_events=True,
                event_merge_gap_seconds=0.0,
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

        # Step 7: Cut transcript text; retain one recording per row.
        self.chunker = TranscriptChunkGenerator(max_chars=200)
        # Step 8: Organize chunks, merged events, speakers and citations.
        self.documents = SpeechRAGDocumentGenerator()
        # Step 9: Embed nested chunks, retaining one recording per row.
        self.embedding_batch_size = 32
        self.embedding = EmbeddingGenerator(
            embedding_serving=self.embedding_serving,
        )
        # Step 10: Persist the index and citation metadata.
        self.index_writer = VectorIndexGenerator(
            output_index_path=self.out / "index.json",
            embedding_id=self.embedding_id,
        )

    def forward(self):
        resume = getattr(self, "resume", False)
        from dataflow.utils.speech.rag_run import prepare_rag_run
        prepare_rag_run(self.out, resume, [
            "prepare", *(["sed"] if self.sed else []), "segment", "asr",
            *(["align"] if self.aligner else []), *(["diarization"] if self.diarization else []),
            "transcript_chunks", "documents", "embedding", "index",
        ])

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

        # Step 7: Cut transcript text; retain one recording per row.
        self.chunker.run(
            storage=self.storage.step(),
            input_record_key="speech_result",
        )
        # Step 8: Organize retrieval documents without splitting or merging again.
        self.documents.run(
            storage=self.storage.step(),
            input_record_key="speech_result",
        )
        # Step 9: Embed nested chunks.
        embedding_storage = self.storage.step()
        frame = embedding_storage.read("dataframe").copy()
        frame["speech_result"] = frame["speech_result"].map(deepcopy)
        batches = prepare_embedding_batches(frame, batch_size=self.embedding_batch_size)
        for batch in batches:
            batch_storage = DummyStorage()
            batch_storage.set_data(batch.frame)
            self.embedding.run(
                storage=batch_storage,
                input_key="text",
                output_key="embedding",
            )
            apply_document_embeddings(
                batch, batch_storage.read("dataframe")["embedding"].tolist(),
            )
        embedding_storage.write(frame)
        # Step 10: Save the index.
        index_storage = self.storage.step()
        frame = index_storage.read("dataframe")
        document_storage = DummyStorage()
        document_storage.set_data(prepare_index_frame(frame))
        self.index_writer.run(
            storage=document_storage,
            input_key="document",
            input_embedding_key="embedding",
        )
        index_storage.write(frame)
        return self.storage.step()


if __name__ == "__main__":
    model = SpeechRAGBuildPipeline()
    model.forward()
