"""Rerank structured candidates independently of retrieval and task selection."""

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.retrieval.ranking import rerank_hits
from dataflow.utils.storage import DataFlowStorage


@OPERATOR_REGISTRY.register()
class Reranker(OperatorABC):
    def __init__(self, rerank_serving):
        if not callable(getattr(rerank_serving, "rerank", None)):
            raise TypeError("A rerank-capable service is required")
        self.serving = rerank_serving
        self.logger = get_logger()
        self.logger.info(f"Initializing {self.__class__.__name__}...")

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子独立重排候选文档，保留全部候选和 metadata，不执行任务专属去重或截断。\n\n"
                "输入参数:\n"
                "- rerank_serving: 实现 rerank 的服务，必填\n"
                "- input_question_key: 问题列 (默认: 'question')\n"
                "- input_key: 候选文档列表列 (默认: 'candidates')\n"
                "输出参数:\n"
                "- output_key: 排序后的候选列 (默认: 'ranked_candidates')\n"
                "- 新增 rerank_score，返回 output_key；拒绝覆盖或重复重排\n"
            )
        else:
            return (
                "This operator independently reranks candidates, retaining all documents and "
                "metadata without task-specific deduplication or truncation.\n\n"
                "Input Parameters:\n"
                "- rerank_serving: Required service implementing rerank\n"
                "- input_question_key: Question column (default: 'question')\n"
                "- input_key: Candidate document list column (default: 'candidates')\n"
                "Output Parameters:\n"
                "- output_key: Sorted candidates (default: 'ranked_candidates')\n"
                "- Adds rerank_score and returns output_key; rejects overwrites/repeated reranking\n"
            )

    def run(
        self,
        storage: DataFlowStorage,
        input_question_key="question",
        input_key="candidates",
        output_key="ranked_candidates",
    ):
        self.logger.info(f"Running {self.__class__.__name__}...")
        keys = (input_question_key, input_key, output_key)
        if (
            any(not isinstance(k, str) or not k.strip() for k in keys)
            or len(set(keys)) != 3
        ):
            raise ValueError("Input and output keys must be distinct nonempty strings")
        frame = storage.read("dataframe").copy()
        if output_key in frame:
            raise ValueError("Output already exists")
        for key in (input_question_key, input_key):
            if key not in frame:
                raise KeyError(key)
        frame[output_key] = [
            rerank_hits(row[input_question_key], row[input_key], self.serving)
            for row in frame.to_dict("records")
        ]
        storage.write(frame)
        return output_key
