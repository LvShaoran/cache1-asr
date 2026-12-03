"""Create text chunks and their times, without document/SED/speaker assembly."""

import pandas as pd
from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage
from dataflow.utils.speech.chunks import TranscriptChunker
from dataflow.utils.speech.record_identity import recording_source_id
from dataflow.utils.speech.stage_support import update_records


@OPERATOR_REGISTRY.register()
class TranscriptChunkGenerator(OperatorABC):
    """Create text chunks and their times, without document/SED/speaker assembly."""

    def __init__(self, max_chars=200):
        self.logger = get_logger()
        self.logger.info(f"Initializing {self.__class__.__name__}...")
        self.chunker = TranscriptChunker(max_chars=max_chars)

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子将窗口转写和强制对齐结果组织为一文本块一行的检索数据。\n\n"
                "输入参数:\n"
                "- max_chars: 每块字符数上限，默认200；含标点和内部空白，不计首尾空白\n"
                "- input_text_key/input_alignment_key: 输入列，默认'transcript'/'alignment'\n"
                "- input_source_id_key/input_window_id_key: 来源和窗口ID列，默认'source_audio_id'/'window_id'\n"
                "- input_window_start_key/input_window_end_key: "
                "原录音中的窗口起止秒数，默认'window_start_seconds'/'window_end_seconds'\n"
                "- output_key/output_chunk_id_key: 文本和ID输出列，默认'chunk_text'/'chunk_id'\n"
                "- output_start_key/output_end_key: 块时间输出列，默认'chunk_start_seconds'/'chunk_end_seconds'\n"
                "- output_timestamp_level_key: 定位级别列，默认'timestamp_level'\n"
                "- output_parent_window_key: 父窗口原始行字典列，默认'parent_window'\n"
                "输出参数:\n"
                "- 返回output_key；一个窗口展开为多个文本块，保留来源ID、窗口ID和窗口时间列\n"
                "- 父窗口全部原始字段存入parent_window；alignment、WER/CER及其他标注不冒充块级结果\n"
                "- 忽略标点、空白及大小写后逐字验证对齐文本与转写相同，使用原转写保留标点\n"
                "- 优先按句末标点或换行组织句子，再合并成块；长句按完整对齐单元拆分\n"
                "- 单个对齐单元超过上限时仍完整保留；句界为规则判断，不保证语言学分句\n"
                "- alignment级时间为窗口起点加块内对齐边界，不在单元内部猜测时间\n"
                "- 对齐缺失、无效或文本不匹配时保留整段转写，允许超过上限，标记window级并使用窗口边界\n"
                "- 空白/纯标点转写、无效来源ID或窗口时间记录日志并跳过；缺列、输出列冲突报错\n"
                "- chunk_id由来源、窗口、文本位置、内容和时间确定，不依赖行号或路径；不跨窗口合并或去重\n"
                "- 录音模式: 指定 input_record_key，读取 segments 的 transcript/asr_alignment，新增 "
                "transcript_chunks，保持一录音一行并返回 input_record_key。\n"
            )
        else:
            return (
                "This operator expands aligned transcript windows into retrieval text chunks.\n\n"
                "Input Parameters:\n"
                "- max_chars: Character limit including punctuation/internal whitespace, default "
                "200\n"
                "- input_text_key/input_alignment_key: Defaults 'transcript'/'alignment'\n"
                "- input_source_id_key/input_window_id_key: Defaults 'source_audio_id'/'window_id'\n"
                "- input_window_start_key/input_window_end_key: Source recording bounds, defaults "
                "'window_start_seconds'/'window_end_seconds'\n"
                "- output_key/output_chunk_id_key: Defaults 'chunk_text'/'chunk_id'\n"
                "- output_start_key/output_end_key: Defaults 'chunk_start_seconds'/'chunk_end_seconds'\n"
                "- output_timestamp_level_key: Default 'timestamp_level'\n"
                "- output_parent_window_key: Original parent row dictionary, default 'parent_window'\n"
                "Output Parameters:\n"
                "- Returns output_key; emits one row per chunk with source/window IDs and window "
                "bounds\n"
                "- Stores all original fields in parent_window; parent alignment/scores are not "
                "chunk annotations\n"
                "- Matches transcript and alignment ignoring punctuation, whitespace and case; "
                "preserves original wording\n"
                "- Packs rule-based sentences, splitting long sentences only between alignment "
                "units\n"
                "- Oversized indivisible units remain intact; sentence boundaries are heuristic\n"
                "- alignment timestamps add window offset to unit bounds without interpolation\n"
                "- Missing/invalid/mismatched alignment falls back to the whole transcript and "
                "window bounds, even over limit\n"
                "- Logs/skips blank/punctuation-only text, invalid IDs/bounds; missing columns or "
                "output collisions raise\n"
                "- Stable chunk IDs use source/window, text positions/content and times, not row "
                "indices or file paths\n"
                "- No cross-window merging or deduplication\n"
                "- Recording mode: set input_record_key to read segment transcript/asr_alignment, add "
                "transcript_chunks, preserve one row per recording and return input_record_key.\n"
            )

    def run(
        self,
        storage: DataFlowStorage,
        input_text_key="transcript",
        input_alignment_key="alignment",
        input_source_id_key="source_audio_id",
        input_window_id_key="window_id",
        input_window_start_key="window_start_seconds",
        input_window_end_key="window_end_seconds",
        output_key="chunk_text",
        output_chunk_id_key="chunk_id",
        output_start_key="chunk_start_seconds",
        output_end_key="chunk_end_seconds",
        output_timestamp_level_key="timestamp_level",
        output_parent_window_key="parent_window",
        input_record_key=None,
    ):
        self.logger.info(f"Running {self.__class__.__name__}...")
        if input_record_key is not None:
            return update_records(storage, input_record_key, self._recording)
        frame = self.chunker.process(
            storage.read("dataframe"),
            input_text_key,
            input_alignment_key,
            input_source_id_key,
            input_window_id_key,
            input_window_start_key,
            input_window_end_key,
            output_key,
            output_chunk_id_key,
            output_start_key,
            output_end_key,
            output_timestamp_level_key,
            output_parent_window_key,
        )
        storage.write(frame)
        return output_key

    def _recording(self, result):
        if "transcript_chunks" in result:
            raise ValueError("transcript_chunks already exists")
        rate = result["normalized_audio"]["normalization"]["normalized_sample_rate"]
        source = recording_source_id(result)
        chunks = []
        for segment in result["segments"]:
            alignment = segment.get("asr_alignment", {})
            if alignment and alignment.get("status") not in (
                "valid",
                "empty_text",
                "not_run_disabled",
            ):
                raise RuntimeError("Requested alignment did not produce a valid result")
            frame = pd.DataFrame(
                [
                    dict(
                        transcript=segment["transcript"],
                        alignment=alignment.get("items"),
                        source_audio_id=source,
                        window_id=segment["id"],
                        window_start_seconds=segment["start_sample"] / rate,
                        window_end_seconds=segment["end_sample"] / rate,
                    )
                ]
            )
            for row in self.chunker.process(frame).to_dict("records"):
                # IDs refer to the original segment; no copy of its transcript/alignment payload.
                chunks.append(
                    dict(
                        chunk_id=row["chunk_id"],
                        segment_id=segment["id"],
                        text=row["chunk_text"],
                        start_seconds=row["chunk_start_seconds"],
                        end_seconds=row["chunk_end_seconds"],
                        timestamp_level=(
                            "segment"
                            if row["timestamp_level"] == "window"
                            else row["timestamp_level"]
                        ),
                    )
                )
        result["transcript_chunks"] = chunks
        return result
