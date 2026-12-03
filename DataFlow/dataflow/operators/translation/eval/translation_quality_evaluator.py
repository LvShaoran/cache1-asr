"""Corpus BLEU and chrF, grouped by dataset/split/direction; no ASR normalization."""

from collections import defaultdict

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage
from dataflow.utils.registry import OPERATOR_REGISTRY


def validate_records(rows, allow_empty_source=False, allow_missing_references=False):
    if not rows:
        raise ValueError("Empty benchmark cannot be evaluated")
    seen, reference_counts = set(), {}
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Record {i} must be an object")
        for key in ("sample_id", "dataset", "split", "direction", "source"):
            if key == "source" and allow_empty_source and isinstance(row.get(key), str):
                continue
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Record {i} needs a nonempty {key}")
        if row["direction"] not in {"zh-en", "en-zh"} or row["split"] not in {
            "development",
            "test",
        }:
            raise ValueError(f"Record {i}: unsupported direction/split")
        group = (row["dataset"], row["split"], row["direction"])
        identity = (*group, row["sample_id"])
        if identity in seen:
            raise ValueError(f"Duplicate sample identity at record {i}")
        seen.add(identity)
        refs = row.get("references")
        if (
            not isinstance(refs, list)
            or not refs
            or any(
                not isinstance(r, str)
                or (not r.strip() and not allow_missing_references)
                for r in refs
            )
        ):
            raise ValueError(f"Record {i} needs a nonempty references list")
        if reference_counts.setdefault(group, len(refs)) != len(refs):
            raise ValueError("Each metric group must have a fixed reference count")


@OPERATOR_REGISTRY.register()
class TranslationQualityEvaluator(OperatorABC):
    """Score translation groups with fixed SacreBLEU and chrF settings."""

    def __init__(self):
        self.logger = get_logger()
        self.logger.info(f"Initializing {self.__class__.__name__}...")
        try:
            import sacrebleu
            from sacrebleu.metrics import BLEU, CHRF
        except ImportError as exc:
            raise ImportError(
                "Install the translation extra: pip install -e '.[translation]'"
            ) from exc
        self.version, self.BLEU, self.CHRF = sacrebleu.__version__, BLEU, CHRF

    @staticmethod
    def get_desc(lang: str = "en"):
        """
        Provides a description of the operator's function and parameters.
        """
        if lang == "zh":
            return (
                "该算子按 dataset、split、direction 分组计算语料级 BLEU/chrF；失败译文按空串计分并单独计数。\n\n"
                "输入参数:\n"
                "- 平铺输入: sample_id、dataset、split、direction、source、references、translation、translatio"
                "n_details\n"
                "- input_record_key: 录音字段；非 None 时读取 speech_translation 内匹配的译文和参考 (默认: None)\n"
                "- output_summary_path: 录音模式的可选汇总保存路径 (默认: None)\n"
                "输出参数:\n"
                "- 返回分组评分汇总字典；分值范围 0–100，越高越好\n"
                "- 平铺模式只读，不写阶段文件；录音模式更新 evaluation_status 并写回录音行\n"
                "- 只使用 SacreBLEU 分词，不应用 ASR 数字/字形规则\n"
            )
        else:
            return (
                "This operator computes corpus BLEU/chrF by dataset, split and direction, scoring "
                "failed translations as empty hypotheses and counting failures separately.\n\n"
                "Input Parameters:\n"
                "- Flat input: sample_id, dataset, split, direction, source, references, "
                "translation and translation_details\n"
                "- input_record_key: Recording field; reads matching translations/references from "
                "speech_translation when set (default: None)\n"
                "- output_summary_path: Optional summary file path in recording mode (default: None)\n"
                "Output Parameters:\n"
                "- Returns a grouped score summary dictionary; scores range from 0 to 100, higher "
                "is better\n"
                "- Flat mode is read-only; recording mode updates evaluation_status and writes "
                "recording rows\n"
                "- Uses SacreBLEU tokenization without ASR number/glyph rules\n"
            )

    def evaluate(self, rows, allow_empty_source=False, allow_missing_references=False):
        # Cascaded speech translation may have a legitimate empty ASR output.
        # It must remain in corpus scoring, without replacing it by reference text.
        validate_records(
            rows,
            allow_empty_source=allow_empty_source,
            allow_missing_references=allow_missing_references,
        )
        groups = defaultdict(list)
        for row in rows:
            groups[(row["dataset"], row["split"], row["direction"])].append(row)
        summaries = []
        for (dataset, split, direction), records in sorted(groups.items()):
            all_records = records
            records = [
                r for r in records if all(ref.strip() for ref in r["references"])
            ]
            missing = len(all_records) - len(records)
            if not records:
                summaries.append(
                    dict(
                        dataset=dataset,
                        split=split,
                        direction=direction,
                        total=len(all_records),
                        scored_total=0,
                        missing_reference_count=missing,
                        generated=0,
                        failed=0,
                        complete=False,
                        bleu=None,
                        chrf=None,
                        missing_reference_policy="Excluded from translation metrics only; outputs retained",
                    )
                )
                continue
            predictions, failures = [], 0
            for row in records:
                text = row.get("translation")
                ok = (
                    row.get("translation_details", {}).get("status") == "generated"
                    and isinstance(text, str)
                    and bool(text.strip())
                )
                predictions.append(text if ok else "")
                failures += not ok
            references = [
                list(refs) for refs in zip(*(r["references"] for r in records))
            ]
            bleu = self.BLEU(
                tokenize="zh" if direction == "en-zh" else "13a",
                lowercase=False,
                smooth_method="exp",
                effective_order=False,
            )
            chrf = self.CHRF(
                char_order=6,
                word_order=0,
                beta=2,
                lowercase=False,
                whitespace=False,
                eps_smoothing=False,
            )
            b, c = (
                bleu.corpus_score(predictions, references),
                chrf.corpus_score(predictions, references),
            )
            summary = dict(
                dataset=dataset,
                split=split,
                direction=direction,
                total=len(records),
                generated=len(records) - failures,
                failed=failures,
                complete=failures == 0,
                bleu=b.score,
                chrf=c.score,
                bleu_signature=str(bleu.get_signature()),
                chrf_signature=str(chrf.get_signature()),
                bleu_counts=b.counts,
                bleu_totals=b.totals,
                hypothesis_length=b.sys_len,
                reference_length=b.ref_len,
                brevity_penalty=b.bp,
            )
            if allow_missing_references:
                summary.update(
                    total=len(all_records),
                    scored_total=len(records),
                    missing_reference_count=missing,
                    missing_reference_policy="Excluded from translation metrics only; generated/failed count scored rows",
                )
            summaries.append(summary)
        return dict(
            sacrebleu_version=self.version,
            scale="0-100; higher is better",
            failure_policy="All rows included; failed translations scored as empty hypotheses",
            normalization="SacreBLEU tokenization only; no ASR number/glyph/semantic exemptions",
            interpretation="Reference matching metrics, not semantic accuracy or CER",
            groups=summaries,
        )

    def run(
        self, storage: DataFlowStorage, input_record_key=None, output_summary_path=None
    ):
        """Return a summary; recording mode also persists evaluation status."""
        self.logger.info(f"Running {self.__class__.__name__}...")
        if input_record_key is not None:
            from dataflow.utils.speech.stage_support import save

            frame = storage.read("dataframe").copy()
            rows = []
            for record in frame[input_record_key]:
                value = record["speech_translation"]
                if value["references"] is None:
                    continue
                rows.append(
                    dict(
                        sample_id=record["recording_id"],
                        dataset=record["dataset"],
                        split=record["split"],
                        direction=value["direction"],
                        source=value["source"],
                        references=value["references"],
                        translation=value["translation"],
                        translation_details=value["translation_details"],
                    )
                )
            summary = (
                self.evaluate(rows, allow_empty_source=True)
                if rows
                else dict(
                    groups=[],
                    scored_total=0,
                    status="no_matching_translation_references",
                )
            )
            for record in frame[input_record_key]:
                value = record["speech_translation"]
                if value["references"] is not None:
                    value["evaluation_status"] = "evaluated"
            if output_summary_path is not None:
                save(output_summary_path, summary)
            storage.write(frame)
            return summary
        return self.evaluate(storage.read("dataframe").to_dict("records"))
