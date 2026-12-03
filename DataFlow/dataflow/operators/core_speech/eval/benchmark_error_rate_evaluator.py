"""Unfiltered benchmark counts, preserving zero-reference insertions."""

from pathlib import Path
from copy import deepcopy
from dataflow.utils.speech.scoring_blocks import build_blocks

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.speech.benchmark import BENCHMARK_LANGUAGES, score_pair
from dataflow.utils.speech.error_rates import SCORING_RULE_VERSION
from dataflow.utils.speech.metrics import aggregate_counts


@OPERATOR_REGISTRY.register()
class BenchmarkErrorRateEvaluator(OperatorABC):
    """Unfiltered benchmark counts, preserving zero-reference insertions."""

    def __init__(self, tokenizer_cache_dir: str, chinese_script="none"):
        self.logger = get_logger()
        self.logger.info(f"Initializing {self.__class__.__name__}...")
        if chinese_script not in ("none", "simplified"):
            raise ValueError("chinese_script must be 'none' or 'simplified'")
        self.chinese_script = chinese_script
        self.cache_dir = Path(tokenizer_cache_dir).resolve()
        self.tokenizer = None

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子按统一 benchmark 规则计算 basic/normalized CER、WER 及 S/D/I 和参考分母，保留全部样本。\n\n"
                "输入参数:\n"
                "- tokenizer_cache_dir: 中文 jieba 分词缓存目录，必填\n"
                "- chinese_script: 'none' 或 'simplified'，后者仅对中文 normalized 评分繁转简 (默认: 'none')\n"
                "- input_reference_key: 平铺输入的参考文本字段 (默认: 'text')\n"
                "- input_prediction_key: 平铺输入的转写字段 (默认: 'transcript')\n"
                "- input_language_key: 语言字段，支持 zh/en/fr (默认: 'language')\n"
                "- input_record_key: 录音结构字段；非 None 时构建共同评分块 (默认: None)\n"
                "输出参数:\n"
                "- output_key: 平铺评分字典字段 (默认: 'benchmark_scores')，平铺模式返回该字段名\n"
                "- blocks: 录音模式保存 scores/default_scores，返回 input_record_key\n"
                "- scores: 录音级汇总所有块的错误数和参考分母；evaluation=none 时为 None\n"
                "- 空参考转写计为插入；中文固定 jieba/HMM=False，英法文按空白分词；法语不应用中英文数字转换\n"
                "- 保留原文，不按错误率筛选或改写样本\n"
            )
        else:
            return (
                "This operator computes basic/normalized CER and WER with benchmark rules, "
                "including S/D/I and reference denominators, while retaining all samples.\n\n"
                "Input Parameters:\n"
                "- tokenizer_cache_dir: Required cache directory for the Chinese jieba tokenizer\n"
                "- chinese_script: 'none' or 'simplified'; conversion affects Chinese normalized "
                "scores only (default: 'none')\n"
                "- input_reference_key: Reference text field for flat rows (default: 'text')\n"
                "- input_prediction_key: Transcription field for flat rows (default: 'transcript')\n"
                "- input_language_key: Language field supporting zh/en/fr (default: 'language')\n"
                "- input_record_key: Recording field; builds common scoring blocks when set (default: "
                "None)\n"
                "Output Parameters:\n"
                "- output_key: Flat score dictionary field (default: 'benchmark_scores'); returned "
                "in flat mode\n"
                "- blocks: Recording mode stores scores/default_scores and returns input_record_key\n"
                "- scores: Recording totals sum errors and reference units across all blocks; "
                "None when evaluation=none\n"
                "- Empty-reference hypotheses count as insertions; Chinese uses jieba/HMM=False, "
                "English/French use whitespace; French skips number conversion\n"
                "- Preserves source text without filtering or rewriting samples\n"
            )

    def evaluate(self, reference, prediction, language):
        if language not in BENCHMARK_LANGUAGES:
            raise ValueError("Benchmark evaluator supports explicit zh/en/fr")
        if not isinstance(reference, str) or not isinstance(prediction, str):
            raise ValueError("Missing text is an error, not an empty transcript")
        if language == "zh" and self.tokenizer is None:
            import jieba

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.tokenizer = jieba.Tokenizer()
            self.tokenizer.tmp_dir = str(self.cache_dir)
            self.tokenizer.initialize()
        scores = score_pair(
            reference, prediction, language, self.tokenizer, self.chinese_script
        )
        if self.chinese_script != "none" and language == "zh":
            scores["chinese_script"] = self.chinese_script
        return scores

    def run(
        self,
        storage: DataFlowStorage,
        input_reference_key="text",
        input_prediction_key="transcript",
        input_language_key="language",
        output_key="benchmark_scores",
        input_record_key=None,
    ):
        self.logger.info(f"Running {self.__class__.__name__}...")
        if input_record_key is not None:
            return self._recordings(storage, input_record_key)
        frame = storage.read("dataframe").copy()
        required = [input_reference_key, input_prediction_key, input_language_key]
        if output_key in required or output_key in frame:
            raise ValueError("Output must be a new column")
        if not frame.empty and any(k not in frame for k in required):
            raise KeyError("Missing reference, prediction or language column")
        frame[output_key] = [
            self.evaluate(
                row[input_reference_key],
                row[input_prediction_key],
                row[input_language_key],
            )
            for row in frame.to_dict("records")
        ]
        storage.write(frame)
        return output_key

    build_blocks = staticmethod(build_blocks)

    def _recordings(self, storage, record_key):
        from dataflow.utils.speech.stage_support import update_records

        def score(result):
            blocks = self.build_blocks(result)
            for block in blocks:
                if result["input_protocol"]["evaluation"] == "none":
                    block.update(scores=None, default_scores=None)
                    continue
                scores = self.evaluate(
                    block["text"], block["transcript"], result["language"]
                )
                default_scores = (
                    deepcopy(scores)
                    if block["transcript"] == block["default_transcript"]
                    else self.evaluate(
                        block["text"], block["default_transcript"], result["language"]
                    )
                )
                block.update(scores=scores, default_scores=default_scores)
            result["blocks"] = blocks
            result["scores"] = None
            if result["input_protocol"]["evaluation"] == "reference":
                result["scores"] = dict(
                    rule_version=SCORING_RULE_VERSION,
                    scope="all_scoring_blocks",
                    **{
                        variant: {
                            metric: aggregate_counts(
                                block["scores"][variant][metric] for block in blocks
                            )
                            for metric in ("cer", "wer")
                        }
                        for variant in ("basic", "normalized")
                    },
                )
                if self.chinese_script != "none" and result["language"] == "zh":
                    result["scores"]["chinese_script"] = self.chinese_script
            return result

        return update_records(storage, record_key, score)
