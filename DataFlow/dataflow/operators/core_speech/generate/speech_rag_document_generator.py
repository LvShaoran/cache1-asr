"""Assemble retrieval documents from completed text chunks and SED annotations."""

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage
from dataflow.utils.speech.stage_support import update_records
from dataflow.utils.speech.record_identity import recording_source_id


@OPERATOR_REGISTRY.register()
class SpeechRAGDocumentGenerator(OperatorABC):
    """Assemble retrieval documents from completed text chunks and SED annotations."""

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
                "该算子将已有文本块、合并后的声音事件和说话人区间组织为检索文档，不重新切块或合并事件。\n\n"
                "输入参数:\n"
                "- input_record_key: 包含 transcript_chunks 和 annotations 的录音字段 (默认: 'speech_result')\n"
                "- SED 事件须已有 merged_items；diarization 可选\n"
                "输出参数:\n"
                "- chunks: 录音内新增文档列表，含 document_id、text、来源、时间和 speaker_ids\n"
                "- 返回 input_record_key，保持一录音一行；引用时间是规范化录音的秒数\n"
            )
        else:
            return (
                "This operator assembles retrieval documents from existing text chunks, merged "
                "sound events and speaker intervals without splitting text or merging events again.\n\n"
                "Input Parameters:\n"
                "- input_record_key: Recording field containing transcript_chunks and annotations "
                "(default: 'speech_result')\n"
                "- SED events require merged_items; diarization is optional\n"
                "Output Parameters:\n"
                "- chunks: Document list added to each recording with document_id, text, source, "
                "times and speaker_ids\n"
                "- Returns input_record_key and preserves recording rows; citation times are seconds on "
                "normalized audio\n"
            )

    def run(self, storage: DataFlowStorage, input_record_key="speech_result"):
        self.logger.info(f"Running {self.__class__.__name__}...")

        def documents(result):
            if "chunks" in result:
                raise ValueError("chunks already exists")
            common = dict(
                source_audio_id=recording_source_id(result),
                audio_path=result["normalized_audio"]["path"],
                recording_id=result["recording_id"],
                dataset=result["dataset"],
            )
            speakers = result["annotations"].get("diarization", {}).get("items") or []
            docs = []
            for chunk in result["transcript_chunks"]:
                start, end = chunk["start_seconds"], chunk["end_seconds"]
                docs.append(
                    dict(
                        common,
                        document_id="transcript:" + chunk["chunk_id"],
                        kind="transcript",
                        text=chunk["text"],
                        start_seconds=start,
                        end_seconds=end,
                        timestamp_level=chunk["timestamp_level"],
                        segment_ids=[chunk["segment_id"]],
                        speaker_ids=sorted(
                            {
                                s["speaker_id"]
                                for s in speakers
                                if s["start_seconds"] < end and s["end_seconds"] > start
                            }
                        ),
                    )
                )
            sed = result["annotations"].get("sed", {})
            if sed.get("items") and "merged_items" not in sed:
                raise ValueError(
                    "RAG requires SED merge_events=True; old SED results need offline migration"
                )
            for row in sed.get("merged_items", []):
                docs.append(
                    dict(
                        common,
                        document_id="event:" + row["event_id"],
                        kind="sound_event",
                        text=row["event_label"],
                        event_label=row["event_label"],
                        start_seconds=row["event_start_seconds"],
                        end_seconds=row["event_end_seconds"],
                        timestamp_level="event",
                        confidence=row["max_confidence"],
                        speaker_ids=[],
                    )
                )
            result["chunks"] = docs
            return result

        return update_records(storage, input_record_key, documents)
