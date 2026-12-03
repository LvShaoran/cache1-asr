from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .generate.speech_input_preparer import SpeechInputPreparer
    from .generate.speech_segment_generator import SpeechSegmentGenerator
    # generate
    from .generate.audio_format_normalizer import AudioFormatNormalizer
    from .generate.sound_event_detection_generator import SoundEventDetectionGenerator
    from .generate.speaker_diarization_generator import SpeakerDiarizationGenerator
    from .generate.transcript_chunk_generator import TranscriptChunkGenerator
    from .generate.speech_forced_alignment_generator import SpeechForcedAlignmentGenerator
    from .generate.tts_generator import TTSGenerator
    from .generate.speech2text_generator import Speech2TextGenerator
    from .generate.speech_rag_document_generator import SpeechRAGDocumentGenerator
    from .generate.speech_rag_answer_generator import SpeechRAGAnswerGenerator
    # eval
    from .eval.benchmark_error_rate_evaluator import BenchmarkErrorRateEvaluator
    from .eval.audio_metadata_evaluator import AudioMetadataEvaluator
    from .eval.asr_quality_evaluator import ASRQualityEvaluator
    # refine
    from .refine.speech_timeline_mapper import SpeechTimelineMapper
else:
    import sys
    from dataflow.utils.registry import LazyLoader, generate_import_structure_from_type_checking

    cur_path = "dataflow/operators/core_speech/"


    _import_structure = generate_import_structure_from_type_checking(__file__, cur_path)
    sys.modules[__name__] = LazyLoader(__name__, "dataflow/operators/core_speech/", _import_structure)
