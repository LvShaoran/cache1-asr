"""User-requested offline threshold1.5 check; preserve the frozen120 experiment."""
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import evaluate_fusion as f

OUT = f.OUT / 'threshold_1p5'
THRESHOLDS = (1, 1.5, 2)
PRIMARY_Q = .03


def table(headers, rows):
    esc = lambda x: str(x).replace('|', '／').replace('\n', ' ')
    return ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] + [
        '| ' + ' | '.join(esc(x) for x in row) + ' |' for row in rows]


def pct(value):
    return 'null' if value is None else f'{value:.2%}'


def main():
    original = f.read(f.OUT / 'verification.json')
    old_hashes = {str(f.OUT / p): h for p, h in original['output_sha256'].items()}
    old_hashes[str(f.OUT / 'verification.json')] = f.sha(f.OUT / 'verification.json')
    assert all(f.sha(p) == h for p, h in old_hashes.items())
    paths = [f.RUN / 'comparison.pretty.json', f.RUN / 'results.json', f.Q0 / 'per_case.pretty.json',
             f.V2 / 'idea1_reannotation_v2_1-120.json', f.V2 / 'clarifications.json',
             f.V2 / 'evaluation/per_difference.json', f.OUT / 'human_corrections.json',
             Path(f.__file__), Path(__file__)]
    hashes = {str(p): f.sha(p) for p in paths}
    q_grid = f.read(f.OUT / 'evaluation_plan.json')['q0_thresholds']
    plan = dict(version='fusion-threshold-1p5-v1', text_threshold_requested=1.5,
                comparison_thresholds=list(THRESHOLDS), primary_q0_threshold=PRIMARY_Q,
                q0_thresholds=q_grid, methods=list(f.METHODS),
                scope='Same120 development cases; post-hoc user-requested sensitivity, not independent validation',
                prediction_rule='Text absolute difference >= threshold; q0 absolute difference > threshold; unchanged fusion',
                threshold_selection='No new optimum selection. Keep q0.03 for primary comparison; export the existing9 q0 settings.',
                repetitions='Existing scores and audio_check flags reused without a new override',
                human_correction_pages=[37], source_sha256=hashes, original_output_sha256=old_hashes,
                new_model_calls=0, new_cost_cny=0)
    OUT.mkdir(exist_ok=True)
    if (OUT / 'protocol.json').exists():
        assert f.read(OUT / 'protocol.json') == plan
    else:
        f.save(OUT / 'protocol.json', plan)
    models = f.load_models()
    assert all(type(m['score_' + side]) is int for m in models for side in ('reference', 'hypothesis'))
    predictions = {f.setting_id(method, t, q): [f.predict(m, method, t, q) for m in models]
                   for method in f.METHODS for t in THRESHOLDS for q in q_grid}
    f.save(OUT / 'grid_predictions.json', predictions)
    # Prediction generation is finished before human labels are loaded.
    humans = f.load_humans(models)
    hold = sorted(h['page_index'] for h in humans.values() if h['clarification'] and not h['explicit_correction'])
    entries = []
    for sid, ps in predictions.items():
        p = ps[0]
        entries.append(dict(setting_id=sid, method=p['method'], text_threshold=p['text_threshold'], q0_threshold=p['q0_threshold'],
                            integrated=f.metric(ps, humans), audio=f.metric(ps, humans, 'human_audio'),
                            integrated_hold11=f.metric(ps, humans, hold_pages=hold)))
    by_id = {e['setting_id']: e for e in entries}
    previous_predictions = f.read(f.OUT / 'grid_predictions.json')
    previous_metrics = {e['setting_id']: e for e in f.read(f.OUT / 'grid_metrics.json')}
    equivalent = 0
    for method in f.METHODS:
        for q in q_grid:
            sid = f.setting_id(method, 1.5, q)
            baseline = f.setting_id(method, 2, q)
            for a, b in zip(predictions[sid], predictions[baseline]):
                assert {k: v for k, v in a.items() if k != 'text_threshold'} == {k: v for k, v in b.items() if k != 'text_threshold'}
                equivalent += 1
            for field in ('integrated', 'audio'):
                assert by_id[sid][field] == previous_metrics[baseline][field]
            for t in (1, 2):
                old_id = f.setting_id(method, t, q)
                assert predictions[old_id] == previous_predictions[old_id]
                assert by_id[old_id]['integrated'] == previous_metrics[old_id]['integrated']
    f.save(OUT / 'grid_metrics.json', entries)
    f.csv_out(OUT / 'threshold_grid.csv', [f.flat_grid(e) for e in entries if e['text_threshold'] == 1.5])
    primary = [by_id[f.setting_id(method, t, PRIMARY_Q)] for method in f.METHODS for t in THRESHOLDS]
    f.save(OUT / 'primary_metrics.json', primary)
    details = []
    for m in models:
        h = humans[m['candidate_id']]
        for method in f.METHODS:
            before = predictions[f.setting_id(method, 1, PRIMARY_Q)][m['page_index']-1]
            after = predictions[f.setting_id(method, 1.5, PRIMARY_Q)][m['page_index']-1]
            truth = f.binary_truth(h['human_integrated'])
            cell = 'UNKNOWN' if truth == 'UNKNOWN' else ('TP' if truth == 'ERROR' else 'FP') if after['alarm'] else ('FN' if truth == 'ERROR' else 'TN')
            details.append(dict(page_index=m['page_index'], candidate_id=m['candidate_id'], method=method,
                                reference=m['reference'], hypothesis=m['hypothesis'],
                                score_reference=m['score_reference'], score_hypothesis=m['score_hypothesis'],
                                text_delta=after['text_delta'], q0_delta=after['q0_delta'], q0_direction=after['q0_direction'],
                                text_direction_before=before['text_direction'], text_direction_after=after['text_direction'],
                                prediction_before=before['prediction'], prediction_after=after['prediction'],
                                prediction_changed=before['prediction'] != after['prediction'],
                                alarm_changed=before['alarm'] != after['alarm'], origin_after=after['decision_origin'],
                                evaluation_after=cell, audio_check=m['audio_check'], text_reason=m['reason'], text_evidence=m['evidence'],
                                human_integrated=h['human_integrated'], human_audio=h['human_audio'],
                                human_clarification=h['clarification'], human_correction=h['explicit_correction']))
    f.save(OUT / 'per_difference.json', details)
    f.csv_out(OUT / 'all_120_both_methods.csv', details)
    changed = [d for d in details if d['prediction_changed']]
    f.csv_out(OUT / 'prediction_changes.csv', changed, list(details[0]))
    repeats = [d for d in details if d['audio_check'] != 'NONE']
    f.csv_out(OUT / 'repetition_cases.csv', repeats, list(details[0]))
    for method in f.METHODS:
        f.csv_out(OUT / f'{method}_suspected_errors.csv', [d for d in details if d['method'] == method and d['prediction_after'] == 'ERROR'], list(details[0]))
    repetition_models = [m for m in models if m['audio_check'] != 'NONE']
    weak = [m for m in models if abs(m['score_reference'] - m['score_hypothesis']) == 1]
    summary = dict(total_cases=120, integer_scores=True, threshold_1p5_equivalent_to_2=True,
                   equivalent_predictions_checked=equivalent, q0_grid=q_grid, primary_q0=.03,
                   weak_difference_one_pages=[m['page_index'] for m in weak],
                   repetition_marked_pages=[m['page_index'] for m in repetition_models],
                   repetition_difference_one_pages=[m['page_index'] for m in weak if m['audio_check'] != 'NONE'],
                   human_integrated_denominator=primary[0]['integrated']['labeled'],
                   repetition_flags_are_model_predictions=True, predictions_before_human_join=True,
                   new_model_calls=0, new_cost_cny=0)
    f.save(OUT / 'summary.json', summary)
    lines = ['# 原120条：文本分差阈值1.5的补充计算', '',
             '复用已有文本分数、q0及v2人工复核；q0主阈值固定0.03。**当前A/B评分均为整数，因此文本阈值1.5与2完全等效。** 在原有9个q0阈值、两方法、120条上逐条核对2160项预测一致。此为用户要求的开发数据补充分析，不改旧冻结实验，不重跑模型，不产生费用。', '',
             '[逐条结果](all_120_both_methods.csv) · [预测变化](prediction_changes.csv) · [重复/磕绊条目](repetition_cases.csv) · [原9个q0阈值对照](threshold_grid.csv) · [指标JSON](primary_metrics.json) · [核验](verification.json)', '',
             '## 主结果：按人工综合判断', '',
             '沿用第37条综合判断更正为R；真实错误53、无错45、不确定22。四格分母98；人工不确定不进四格，但保留于120条输出统计。空项是未报警，仍可形成FN或TN，不等于确认正确。', '']
    lines += table(['方法', '文本阈值', 'TP', 'FP', 'FN', 'TN', '精确率', '召回率', 'F1', '准确率', '误报率'], [
        [f.METHODS[e['method']], e['text_threshold'], *[e['integrated'][k] for k in ('TP', 'FP', 'FN', 'TN')],
         *[pct(e['integrated'][k]) for k in ('precision', 'recall', 'f1', 'accuracy', 'fpr')]] for e in primary])
    lines += ['', '输出数量及覆盖率以全部120条为分母：', '']
    lines += table(['方法', '文本阈值', '疑似错/预测对/空', '覆盖率', '空项率', '报警未核实'], [
        [f.METHODS[e['method']], e['text_threshold'], '/'.join(str(e['integrated']['prediction_counts'][k]) for k in ('ERROR', 'CORRECT', 'EMPTY')),
         pct(e['integrated']['coverage']), pct(e['integrated']['empty_rate']), e['integrated']['unknown_alarms']] for e in primary if e['text_threshold'] != 2])
    lines += ['', '从1提高到1.5，两方法均减少2条误报（第58、100条），同时少找出5条人工综合确认的错误（第2、15、28、88、94条）。精确率提高、召回和F1下降。被取消的两条误报均没有模型重复/磕绊标记；这不是仅针对重复现象的修复。', '',
              '## 重复/磕绊发生了什么', '',
              '提示词要求没有独立内容矛盾的重复/磕绊候选**分差至多1**，不是统一设为1。本批模型标记15条，其中12条差0分、3条差1分。提高到1.5后，这3条的文本方向全部取消。全部120条共有20条差1分，因此另外17条未带重复标记的弱偏好也同时取消。标记由模型产生，不等于人工确认录音确有磕绊。', '']
    chosen = [d for d in details if d['page_index'] in summary['repetition_difference_one_pages']]
    lines += table(['页', 'reference／hypothesis', '方法', '文本R/H分', 'q0方向', '阈值1→1.5', '人工综合'], [
        [d['page_index'], (d['reference'] or '∅')+'／'+(d['hypothesis'] or '∅'), f.METHODS[d['method']],
         f"{d['score_reference']}/{d['score_hypothesis']}", d['q0_direction'], f.PRED[d['prediction_before']]+'→'+f.PRED[d['prediction_after']], f.LABELS[d['human_integrated']]] for d in chosen])
    lines += ['', '第47条文本的1分偏好与q0相反；取消文本方向后，方法一从空变成预测正确，方法二保持正确。第54条仍由q0给H方向，两方法均不变。第63条q0也无方向，两方法从预测正确变为空。', '',
              '重复标记中仍有5条报警（第45、74、76、104、118条），在两方法、阈值1和1.5下均相同：它们的文本分差为0，报警由q0偏R触发。提高文本阈值不会消除这些音频相对偏好。这里没有增加“重复一律宽免”或改变q0阈值。', '']
    retained = [d for d in repeats if d['method'] == 'equal' and d['prediction_after'] == 'ERROR']
    lines += table(['页', 'reference／hypothesis', '文本分差', 'q0分差', '人工综合', '人工发音'], [
        [d['page_index'], (d['reference'] or '∅')+'／'+(d['hypothesis'] or '∅'), d['text_delta'], f"{d['q0_delta']:+.6f}",
         f.LABELS[d['human_integrated']], f.LABELS[d['human_audio']]] for d in retained])
    lines += ['', '## 第一阶段发音诊断与澄清敏感性', '',
              '发音口径有错24、无错90、不确定6；上下文确认的选词错误可能仍与录音相容，因此发音诊断与综合主表分开。本批第一阶段并非全部严格局部独立判断，沿用旧报告的限制。', '']
    lines += table(['方法', '文本阈值', 'TP', 'FP', 'FN', 'TN', '精确率', '召回率', 'F1'], [
        [f.METHODS[e['method']], e['text_threshold'], *[e['audio'][k] for k in ('TP', 'FP', 'FN', 'TN')],
         *[pct(e['audio'][k]) for k in ('precision', 'recall', 'f1')]] for e in primary if e['text_threshold'] != 2])
    lines += ['', '暂缓尚未解决的11条澄清（仍保留已明确更正的第37条），只改变人工评价分母，不改变预测；完整指标保存在primary_metrics.json。', '']
    lines += table(['方法', '文本阈值', 'TP', 'FP', 'FN', 'TN', '精确率', '召回率', 'F1'], [
        [f.METHODS[e['method']], e['text_threshold'], *[e['integrated_hold11'][k] for k in ('TP', 'FP', 'FN', 'TN')],
         *[pct(e['integrated_hold11'][k]) for k in ('precision', 'recall', 'f1')]] for e in primary if e['text_threshold'] != 2])
    lines += ['', '## 可复现性与范围', '',
              '原始A/B整数分、映射、q0及v2原始人工记录逐条校验；先生成预测再加入人工对照。原阈值1与2的全部网格预测、指标与旧冻结产物复现一致；阈值1.5与2的两方法×9q0阈值×120条预测全部一致。旧实验60个产物及其核验清单哈希保持不变。', '',
              '主比较只把文本阈值由1改为1.5，q0固定0.03；附表保留原9个q0阈值，没有另选最优或调整会议结果。新24条、两场会议和实验B未参与本轮评价。', '']
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n')
    assert all(f.sha(p) == h for p, h in {**old_hashes, **hashes}.items())
    assert len(weak) == 20 and len(repetition_models) == 15
    assert summary['repetition_difference_one_pages'] == [47, 54, 63]
    assert all(d['text_delta'] == 0 and d['origin_after'] == 'Q0_ONLY' for d in retained)
    assert [d['page_index'] for d in retained] == [45, 74, 76, 104, 118]
    (OUT / 'evaluate_threshold_1p5.snapshot.py').write_bytes(Path(__file__).read_bytes())
    f.save(OUT / 'verification.json', dict(
        finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), cases=120,
        original60_outputs_unchanged=True, original_source_hashes_unchanged=True,
        raw_score_mapping_and_original_annotations_verified=True, original_t1_t2_predictions_reproduced=4320,
        threshold_1p5_equals_2_predictions_checked=equivalent, original_t2_integrated_audio_metrics_reproduced=True,
        predictions_before_human_join=True, original_rules_unchanged=True, new_model_calls=0, new_cost_cny=0,
        outputs_sha256={p.name: f.sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != 'verification.json'}))
    print('threshold1.5 == threshold2 for', equivalent, 'predictions; report:', OUT / 'report.md')


if __name__ == '__main__':
    main()
