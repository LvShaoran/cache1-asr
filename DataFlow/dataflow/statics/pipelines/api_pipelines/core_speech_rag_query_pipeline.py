"""Query an existing speech RAG index; edit parameters in __init__."""
import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dataflow.operators.core_speech import (
    SpeechRAGAnswerGenerator,
)
from dataflow.operators.core_text import PandasOperator, Reranker, RetrievalGenerator
from dataflow.serving.api_llm_serving_request import APILLMServing_request
from dataflow.serving.api_text_retrieval_serving import (
    APIEmbeddingServing,
    APIRerankServing,
)
from dataflow.serving.local_vector_retrieval_serving import LocalVectorRetrievalServing
from dataflow.utils.speech.rag import validate_document
from dataflow.utils.speech.retrieval import select_speech_evidence, validate_query_frame
from dataflow.utils.storage import FileStorage


class SpeechRAGQueryPipeline:
    def __init__(self, base_dir: str | Path | None = None):
        """Configure paths relative to base_dir, or this script's directory."""
        base = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent
        self.out = base / 'outputs' / 'rag_query'
        self.storage = FileStorage(
            first_entry_file_name=str(base / 'inputs' / 'rag_query.jsonl'),
            cache_path=str(self.out / 'steps'),
            file_name_prefix='rag_query',
            cache_type='jsonl',
            preserve_json_types=True,
        )
        enable_rerank = False

        self.embedding_serving = APIEmbeddingServing(
            api_url=os.environ['DF_RAG_EMBED_API_URL'],
            model_name=os.environ['DF_RAG_EMBED_MODEL'],
            key_name_of_api_key=os.environ.get('DF_RAG_EMBED_KEY_ENV') or None,
            input_type=os.environ.get('DF_RAG_EMBED_QUERY_INPUT_TYPE') or None,
        )
        self.embedding_id = os.environ.get('DF_RAG_EMBED_ID') or (
            self.embedding_serving.api_url + '#' + self.embedding_serving.model_name
        )
        self.rerank_serving = None
        if enable_rerank:
            self.rerank_serving = APIRerankServing(
                api_url=os.environ['DF_RAG_RERANK_API_URL'],
                model_name=os.environ['DF_RAG_RERANK_MODEL'],
                key_name_of_api_key=os.environ.get('DF_RAG_RERANK_KEY_ENV') or None,
            )
        self.llm_serving = APILLMServing_request(
            api_url=os.environ['DF_RAG_LLM_API_URL'],
            model_name=os.environ['DF_RAG_LLM_MODEL'],
            key_name_of_api_key=os.environ.get('DF_RAG_LLM_KEY_ENV', 'DF_RAG_LLM_API_KEY'),
            max_workers=1,
            max_retries=1,
        )

        # Step 1: Retrieve structured candidates; local search does not rerank or answer.
        candidate_k = 20
        top_k = 5
        if not 1 <= top_k <= candidate_k:
            raise ValueError("Require 1 <= top_k <= candidate_k")
        self.retrieval_serving = LocalVectorRetrievalServing(
            input_index_path=base / 'outputs' / 'rag_build' / 'index.json',
            embedding_serving=self.embedding_serving,
            embedding_id=self.embedding_id,
            candidate_k=candidate_k,
        )
        self.retriever = RetrievalGenerator(
            llm_serving=self.retrieval_serving,
            system_prompt="",
        )
        # Step 2: Optional model reranking, retaining all candidates and metadata.
        self.reranker = None
        if enable_rerank:
            self.reranker = Reranker(rerank_serving=self.rerank_serving)
        # Step 3: Speech-specific deduplication and final top-k selection.
        selection_input_key = 'ranked_candidates' if self.reranker else 'candidates'
        self.selector = PandasOperator(process_fn=[
            lambda frame: select_speech_evidence(
                frame, top_k=top_k, input_key=selection_input_key, output_key='hits',
            ),
        ])
        # Step 4: Answer using retrieved evidence and validated citation IDs.
        self.answer = SpeechRAGAnswerGenerator(
            llm_serving=self.llm_serving,
            output_dir=self.out / 'answers',
        )

    def forward(self):
        # Keep the existing synchronous entry, including callers with a running loop.
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._forward())
        with ThreadPoolExecutor(max_workers=1) as executor:
            return executor.submit(lambda: asyncio.run(self._forward())).result()

    async def _forward(self):
        self.out.mkdir(parents=True, exist_ok=False)
        # Validate speech metadata outside the generic serving, including old indexes.
        index = self.retrieval_serving.load_index()
        for document in index.documents:
            validate_document(document)
        # Step 1: Retrieve candidates through the existing asynchronous operator.
        retrieval_storage = self.storage.step()
        frame = retrieval_storage.read("dataframe")
        validate_query_frame(frame)
        output_key = await self.retriever.run(
            storage=retrieval_storage,
            input_key='question',
            output_key='candidates',
        )
        if output_key is None:
            raise RuntimeError("Local vector retrieval failed; no retrieval stage was written")
        # Step 2: Rerank once, before speech deduplication and top-k selection.
        if self.reranker:
            self.reranker.run(
                storage=self.storage.step(),
                input_question_key='question',
                input_key='candidates',
                output_key='ranked_candidates',
            )
        # Step 3: Select final speech evidence without another model call.
        self.selector.run(storage=self.storage.step())
        # Step 4: Generate answers and citations.
        self.answer.run(
            storage=self.storage.step(),
            input_question_key='question',
            input_hits_key='hits',
        )
        return self.storage.step()


if __name__ == '__main__':
    model = SpeechRAGQueryPipeline()
    model.forward()
