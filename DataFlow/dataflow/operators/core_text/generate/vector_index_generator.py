"""Persist a common vector index while preserving arbitrary document metadata."""

from copy import deepcopy

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.retrieval.index import VectorIndex
from dataflow.utils.storage import DataFlowStorage


@OPERATOR_REGISTRY.register()
class VectorIndexGenerator(OperatorABC):
    def __init__(self, output_index_path, embedding_id):
        self.logger = get_logger()
        self.logger.info(f"Initializing {self.__class__.__name__}...")
        self.index_path = output_index_path
        self.embedding_id = embedding_id

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子保存文档和向量索引，完整保留附加 metadata，不解释任务专属字段。\n\n"
                "输入参数:\n"
                "- output_index_path: 索引输出路径，必填\n"
                "- embedding_id: 向量模型及部署标识，必须与检索端一致\n"
                "- input_key: 文档字典列，需包含 document_id、text (默认: 'document')\n"
                "- input_embedding_key: 对应向量列 (默认: 'embedding')\n"
                "输出参数:\n"
                "- 索引文件包含 schema_version、embedding_id、documents 和 vectors\n"
                "- 原表写入阶段存储并返回 input_key；不增加数据列\n"
            )
        else:
            return (
                "This operator saves a document/vector index, preserving arbitrary metadata "
                "without interpreting task-specific fields.\n\n"
                "Input Parameters:\n"
                "- output_index_path: Required output index path\n"
                "- embedding_id: Embedding model/deployment identity; must match retrieval\n"
                "- input_key: Document dictionary column with document_id and text (default: 'document')\n"
                "- input_embedding_key: Corresponding vector column (default: 'embedding')\n"
                "Output Parameters:\n"
                "- Index contains schema_version, embedding_id, documents and vectors\n"
                "- Writes the unchanged frame and returns input_key; adds no columns\n"
            )

    def run(
        self,
        storage: DataFlowStorage,
        input_key="document",
        input_embedding_key="embedding",
    ):
        self.logger.info(f"Running {self.__class__.__name__}...")
        keys = (input_key, input_embedding_key)
        if (
            any(not isinstance(k, str) or not k.strip() for k in keys)
            or len(set(keys)) != 2
        ):
            raise ValueError(
                "Input document and embedding keys must be distinct nonempty strings"
            )
        frame = storage.read("dataframe").copy()
        for key in keys:
            if key not in frame:
                raise KeyError(key)
        documents = deepcopy(frame[input_key].tolist())
        vectors = frame[input_embedding_key].tolist()
        VectorIndex(documents, vectors, self.embedding_id).save(self.index_path)
        storage.write(frame)
        return input_key
