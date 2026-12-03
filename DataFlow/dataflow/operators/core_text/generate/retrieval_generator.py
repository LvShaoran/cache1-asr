from dataflow import get_logger
from dataflow.core import LLMServingABC, OperatorABC
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage


@OPERATOR_REGISTRY.register()
class RetrievalGenerator(OperatorABC):
    def __init__(self,
                 llm_serving: LLMServingABC,
                 system_prompt: str = "You are a helpful agent.",
                 ):
        self.logger = get_logger()
        self.llm_serving = llm_serving
        self.system_prompt = system_prompt

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子调用异步检索服务并写回结果；输出由服务决定，可为回答或结构化候选列表。\n\n"
                "输入参数:\n"
                "- llm_serving: 实现异步 generate_from_input 的服务，例如 LightRAGServing 或本地向量检索服务\n"
                "- system_prompt: 传给服务的系统提示词 (默认: 'You are a helpful agent.')\n"
                "- input_key: 查询输入列 (默认: 'raw_content')\n"
                "输出参数:\n"
                "- output_key: 服务结果列 (默认: 'generated_content')，返回该字段名\n"
                "- LightRAG 原调用保持；候选结果由后续算子重排或生成回答\n"
            )
        else:
            return (
                "This operator calls an asynchronous retrieval service and writes its outputs, "
                "which may be answers or structured candidate lists depending on the service.\n\n"
                "Input Parameters:\n"
                "- llm_serving: Service implementing async generate_from_input, e.g. LightRAGServing or local vector retrieval\n"
                "- system_prompt: System prompt passed to the service (default: 'You are a helpful agent.')\n"
                "- input_key: Query column (default: 'raw_content')\n"
                "Output Parameters:\n"
                "- output_key: Service result column (default: 'generated_content'); returns its name\n"
                "- Preserves existing LightRAG calls; downstream operators may rerank or answer from candidates\n"
            )

    async def run(self,
            storage: DataFlowStorage,
            input_key: str = "raw_content",
            output_key: str = "generated_content",
            ):
        self.input_key, self.output_key = input_key, output_key
        self.logger.info("Running RetrievalGenerator...")

        # Load the raw dataframe from the input file
        df = storage.read('dataframe')
        self.logger.info(f"Loading, number of tasks: {len(df)}")

        llm_inputs = []
        valid_positions = []
        for position, (_, row) in enumerate(df.iterrows()):
            raw_content = row.get(self.input_key, '')
            if raw_content:
                llm_input = str(raw_content)
                llm_inputs.append(llm_input)
                valid_positions.append(position)

        try:
            self.logger.info("Generating text using the model...")
            generated_outputs = await self.llm_serving.generate_from_input(llm_inputs, self.system_prompt)
            self.logger.info("Text generation completed.")
        except Exception as e:
            self.logger.error(f"Error during text generation: {e}")
            return

        if len(generated_outputs) != len(valid_positions):
            raise RuntimeError(
                f"Response count mismatch: expected {len(valid_positions)}, got {len(generated_outputs)}"
            )

        aligned_outputs = [""] * len(df)
        for position, output in zip(valid_positions, generated_outputs):
            aligned_outputs[position] = output
        df[self.output_key] = aligned_outputs

        output_file = storage.write(df)
        return output_key