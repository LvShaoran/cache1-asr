#!/usr/bin/env python3
"""Evaluate explicit CORRECT predictions as the positive class; keep abstentions."""
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'evidence/capacity/asr_text_context_v2/fusion_evaluation'
SOURCE = BASE / 'text_first'
OUT = BASE / 'correct_positive'
METHODS = {'equal': '两路平等，冲突留空', 'q0_first': 'q0优先', 'text_first': '语义优先'}
TRUTH = {'HYPOTHESIS_ONLY': 'CORRECT', 'BOTH_COMPATIBLE': 'CORRECT',
         'REFERENCE_ONLY': 'ERROR', 'NEITHER_COMPATIBLE': 'ERROR', 'UNCERTAIN': 'UNKNOWN'}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def csv_write(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    source_hashes = read(SOURCE / 'verification.json')['output_sha256']
    source_hashes = {**source_hashes, 'verification.json': sha(SOURCE / 'verification.json')}
    assert all(sha(SOURCE / name) == digest for name, digest in source_hashes.items())
    rows = read(SOURCE / 'per_difference.json')
    predictions = read(SOURCE / 'predictions.json')
    old_metrics = read(SOURCE / 'metrics.json')
    assert len(rows) == len({r['candidate_id'] for r in rows}) == 120
    assert Counter(TRUTH[r['human_integrated']] for r in rows) == {'CORRECT': 45, 'ERROR': 53, 'UNKNOWN': 22}
    assert next(r for r in rows if r['page_index'] == 37)['human_integrated'] == 'REFERENCE_ONLY'
    results, comparisons, per_case = {}, [], []
    for method, name in METHODS.items():
        frozen = {p['candidate_id']: p for p in predictions[method]}
        pages = {k: [] for k in ('TP', 'FP', 'FN', 'TN', 'FN_error', 'FN_empty', 'TN_error', 'TN_empty',
                                'unknown_correct', 'unknown_error', 'unknown_empty')}
        counts = Counter()
        for r in rows:
            output = r[method]
            assert output == frozen[r['candidate_id']]['prediction']
            assert output in ('CORRECT', 'ERROR', 'EMPTY')
            truth = TRUTH[r['human_integrated']]
            assert truth == r['human_binary']
            counts[output] += 1
            positive = output == 'CORRECT'
            if truth == 'UNKNOWN':
                bucket = 'UNKNOWN'
                pages['unknown_' + output.lower()].append(r['page_index'])
            else:
                bucket = ('TP' if truth == 'CORRECT' else 'FP') if positive else ('FN' if truth == 'CORRECT' else 'TN')
                pages[bucket].append(r['page_index'])
                if not positive:
                    pages[bucket + '_' + output.lower()].append(r['page_index'])
            per_case.append(dict(method=method, page_index=r['page_index'], candidate_id=r['candidate_id'],
                reference=r['reference'], hypothesis=r['hypothesis'], prediction=output,
                human_integrated=r['human_integrated'], human_integrated_original=r['human_integrated_original'],
                human_truth=truth, predicted_positive=positive,
                included_in_metrics=truth != 'UNKNOWN', confusion_cell=bucket))
        tp, fp, fn, tn = [len(pages[k]) for k in ('TP', 'FP', 'FN', 'TN')]
        ratio = lambda n, d: n / d if d else None
        result = dict(method=method, name=name, TP=tp, FP=fp, FN=fn, TN=tn,
            precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn), f1=ratio(2*tp, 2*tp+fp+fn),
            n=120, labeled=tp+fp+fn+tn, unknown=22, positives=tp+fn, negatives=fp+tn,
            prediction_counts=dict(counts), unknown_positive_predictions=len(pages['unknown_correct']),
            FN_error=len(pages['FN_error']), FN_empty=len(pages['FN_empty']),
            TN_error=len(pages['TN_error']), TN_empty=len(pages['TN_empty']), pages=pages)
        assert (result['labeled'], result['positives'], result['negatives']) == (98, 45, 53)
        assert tp+fp+result['unknown_positive_predictions'] == counts['CORRECT']
        assert fn == result['FN_error']+result['FN_empty']
        assert tn == result['TN_error']+result['TN_empty']
        # Independent reconciliation with the old error-positive confusion breakdown.
        old = old_metrics[method]['integrated']
        assert set(pages['TP']) == set(old['pages']['TN_correct'])
        assert set(pages['FP']) == set(old['pages']['FN_correct'])
        assert set(pages['FN']) == set(old['pages']['FP']) | set(old['pages']['TN_empty'])
        assert set(pages['TN']) == set(old['pages']['TP']) | set(old['pages']['FN_empty'])
        results[method] = result
        comparisons.append({k: v for k, v in result.items() if k not in ('pages', 'prediction_counts')})
    write('metrics.json', results)
    write('per_case.json', per_case)
    csv_write('per_case.csv', per_case)
    csv_write('comparison.csv', comparisons)
    write('protocol.json', dict(version='explicit-correct-positive-v1', created_at=datetime.now(timezone.utc).isoformat(),
        scope='original120 development; same human integrated labels and page37 correction',
        text_threshold=1, q0_threshold=.03, human_positive=['HYPOTHESIS_ONLY', 'BOTH_COMPATIBLE'],
        human_negative=['REFERENCE_ONLY', 'NEITHER_COMPATIBLE'], excluded_human=['UNCERTAIN'],
        predicted_positive='CORRECT only', predicted_nonpositive=['ERROR', 'EMPTY'],
        abstention='EMPTY kept as original output; counted in FN for human CORRECT, TN for human ERROR',
        source_directory=str(SOURCE), source_sha256=source_hashes,
        prediction_changed=False, thresholds_retuned=False, new_model_calls=0, code_sha256=sha(Path(__file__))))
    lines = ['| 方法 | TP | FP | FN | TN | 精确率 | 召回率 | F1 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in comparisons:
        values = [row['name'], *[str(row[k]) for k in ('TP', 'FP', 'FN', 'TN')],
                  *[f'{row[k]:.2%}' for k in ('precision', 'recall', 'f1')]]
        lines.append('| ' + ' | '.join(values) + ' |')
    report = '''# 原120条：以ASR转写正确为正类

更新：2026-11-30。沿用文本阈值1、q0阈值0.03及三种方法的冻结预测，人工依据仍是综合判断，第37条保留用户更正为REFERENCE_ONLY。没有重跑模型或重新调阈值。

人工正类45条：HYPOTHESIS_ONLY 36条＋BOTH_COMPATIBLE 9条。人工负类53条：REFERENCE_ONLY 51条＋NEITHER_COMPATIBLE 2条。另22条UNCERTAIN不进TP/FP/FN/TN；总评估分母仍为98条。

预测正类仅为明确输出CORRECT。ERROR和EMPTY都属于“未预测为正确”，但原始输出分别保存，EMPTY仍然表示留空，不是确认错误。人工正确而规则留空计FN；人工错误而规则留空计TN。这是对“筛出正确转写”的二分类统计，不能将TN理解为全部被规则明确识别为错误。

''' + '\n'.join(lines) + '''

TP：预测正确，人工也支持ASR；FP：预测正确，但人工认为ASR错误；FN：人工支持ASR，但规则判错或留空；TN：人工认为ASR错误，规则也没有判其正确。

精确率=TP/(TP+FP)，召回率=TP/(TP+FN)，F1=2TP/(2TP+FP+FN)。原表以ERROR为预测正类，非正类合并了CORRECT与EMPTY，因此不能直接将原表TP/TN、FP/FN交换：那会把留空也当成新的预测正类。

留空去向分别为：两路平等FN中22条、TN中16条；q0优先FN中18条、TN中11条；语义优先FN中18条、TN中11条。其余FN/TN来自明确ERROR。三方法在全部120条上的CORRECT数分别26、34、30，其中人工尚不确定分别2、4、3条，未进入精确率分母。

该表只评价原120条开发样本，不能推广为两场会议的效果。语义优先本表F1最高55.56%，两路平等精确率最高75.00%；这与之前以错误为正类的F1衡量不同的筛选目标。

[对照CSV](comparison.csv) · [指标JSON](metrics.json) · [三方法逐条CSV](per_case.csv) · [协议](protocol.json) · [核验](verification.json) · [原错误为正类报告](../text_first/report.md)。

复现：[evaluate_correct_positive.py](/data/lsr/dataflow/scripts/asr_text_context_v2/evaluate_correct_positive.py)。在项目根运行 `PYTHONDONTWRITEBYTECODE=1 python scripts/asr_text_context_v2/evaluate_correct_positive.py`。原冻结预测和人工标签保持不变；按ID核对三方法预测，四格逐条对照旧报告的CORRECT/EMPTY分解，分母及未知样本一致，无新模型调用或费用。
'''
    (OUT / 'report.md').write_text(report)
    (OUT / 'evaluate_correct_positive.snapshot.py').write_bytes(Path(__file__).read_bytes())
    assert all(sha(SOURCE / name) == digest for name, digest in source_hashes.items())
    write('verification.json', dict(verified_at=datetime.now(timezone.utc).isoformat(), source_files_unchanged=len(source_hashes),
        original_cases=120, prediction_rows_verified=360, evaluated_per_method=98, unknown_per_method=22,
        human_correct=45, human_error=53, abstentions_not_counted_as_predicted_correct=True,
        all_cells_reconciled_with_previous_detailed_metrics=True, page37_correction_preserved=True,
        new_model_calls=0, new_cost_cny=0,
        output_sha256={p.name: sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != 'verification.json'}))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
