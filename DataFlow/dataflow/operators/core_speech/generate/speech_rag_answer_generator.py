"""Answer using retrieved evidence and validate citation IDs."""

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.core.prompt import prompt_restrict
from dataflow.prompts.core_speech import SpeechRAGAnswerPrompt
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage
from dataflow.utils.retrieval.index import write_json
from dataflow.utils.speech.rag_answer import SpeechRAGAnswerSupport


@prompt_restrict(SpeechRAGAnswerPrompt)
@OPERATOR_REGISTRY.register()
class SpeechRAGAnswerGenerator(OperatorABC):
    """Answer using retrieved evidence and validate citation IDs."""

    def __init__(self, llm_serving, output_dir):
        self.logger = get_logger()
        self.logger.info(f"Initializing {self.__class__.__name__}...")
        self.serving, self.output_dir = llm_serving, output_dir

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子根据检索证据回答问题，校验引用 ID，并保留证据的来源和说话人信息。\n\n"
                "输入参数:\n"
                "- llm_serving: 文本生成服务，必填\n"
                "- output_dir: 每行回答及证据的保存目录，必填\n"
                "- input_question_key: 问题字段 (默认: 'question')\n"
                "- input_hits_key: 检索证据字段 (默认: 'hits')\n"
                "输出参数:\n"
                "- output_key: 回答及引用字典字段 (默认: 'rag_answer')，返回该字段名\n"
                "- 每行结果另存 output_dir 下；引用 ID 必须来自输入证据\n"
            )
        else:
            return (
                "This operator answers questions from retrieved evidence, validates citation IDs "
                "and retains source and speaker metadata.\n\n"
                "Input Parameters:\n"
                "- llm_serving: Required text generation service\n"
                "- output_dir: Required directory for per-row answers and evidence\n"
                "- input_question_key: Question field (default: 'question')\n"
                "- input_hits_key: Retrieved evidence field (default: 'hits')\n"
                "Output Parameters:\n"
                "- output_key: Answer/citation dictionary field (default: 'rag_answer'); returns "
                "this field name\n"
                "- Saves each result under output_dir; citation IDs must come from input evidence\n"
            )

    def run(
        self,
        storage: DataFlowStorage,
        input_question_key="question",
        input_hits_key="hits",
        output_key="rag_answer",
    ):
        self.logger.info(f"Running {self.__class__.__name__}...")
        from pathlib import Path

        frame = storage.read("dataframe").copy()
        if output_key in frame:
            raise ValueError("Output already exists")
        results = []
        for position, row in enumerate(frame.to_dict("records")):
            directory = Path(self.output_dir) / str(position)
            directory.mkdir(parents=True, exist_ok=False)
            result = SpeechRAGAnswerSupport._generate(
                row[input_question_key], row[input_hits_key], self.serving, directory
            )
            # Preserve speaker metadata in citations without asking the LLM to invent it.
            lookup = {h["document_id"]: h for h in row[input_hits_key]}
            for citation in result["citations"]:
                citation["speaker_ids"] = lookup[citation["document_id"]].get(
                    "speaker_ids", []
                )
            write_json(directory / "result.json", result)
            results.append(result)
        frame[output_key] = results
        storage.write(frame)
        return output_key
