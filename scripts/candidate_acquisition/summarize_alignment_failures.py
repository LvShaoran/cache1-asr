"""Offline concentration analysis of frozen core alignment failures; no inference."""
import csv
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path('/data/lsr/dataflow')
BASE=ROOT/'evidence/capacity/production_1000h/composition/coverage_delivery'
OUT=BASE/'alignment_retry'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def save_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    audit=json.loads((BASE/'source_audit_verification.json').read_text())
    assert sha(BASE/'selected_units.csv')==audit['selection_sha256']
    assert sha(BASE/'source_annotation_mapping.jsonl')==audit['evidence_hashes']['source_annotation_mapping.jsonl']
    selection=list(csv.DictReader((BASE/'selected_units.csv').open(encoding='utf-8-sig')))
    unit_info={(r['dataset'],r['id']):r for r in selection}
    unit_totals=Counter(r['dataset'] for r in selection)
    rows=[json.loads(l) for l in (OUT/'candidates.jsonl').open()]
    unique={(r['record_path'],r['side'],r['item_id']) for r in rows}
    assert len(rows)==len(unique)==4222
    side_totals=Counter(r['side'] for r in rows)
    assert side_totals=={'asr':807,'reference':3415}
    symbol_only=[r for r in rows if not any(unicodedata.category(c)[0] in ['L','N'] for c in r['text'])]
    symbol_counts=Counter(r['dataset'] for r in symbol_only)
    failures_by_unit=defaultdict(Counter);failure_records_by_unit=defaultdict(set)
    failures_by_record=defaultdict(Counter);by_ds=defaultdict(Counter)
    failed_paths={r['record_path'] for r in rows};mapping={}
    for x in rows:
        assert x['original_status']=='invalid_alignment'
        key=(x['dataset'],x['unit']);assert key in unit_info
        failures_by_unit[key][x['side']]+=1
        failure_records_by_unit[key].add(x['record_path'])
        failures_by_record[x['record_path']][x['side']]+=1
        by_ds[x['dataset']][x['side']]+=1
    status_ds=defaultdict(Counter);status_unit=defaultdict(Counter)
    record_counts=Counter();record_counts_unit=Counter();source_paths=defaultdict(set)
    for line in (BASE/'source_annotation_mapping.jsonl').open():
        m=json.loads(line);ds=m['dataset'];key=(ds,m['unit']);assert key in unit_info
        record_counts[ds]+=1;record_counts_unit[key]+=1;source_paths[key].add(m['source_path'])
        for side,field in [('asr','asr_alignment_status'),('reference','reference_alignment_status')]:
            for status,n in m[field].items():
                status_ds[ds][side+'_'+status]+=n;status_unit[key][side+'_'+status]+=n
        if m['record_path'] in failed_paths:mapping[m['record_path']]=m
    assert set(mapping)==failed_paths
    for x in rows:assert x['record_sha256']==mapping[x['record_path']]['record_sha256']
    for ds in unit_totals:
        for side in ['asr','reference']:assert by_ds[ds][side]==status_ds[ds][side+'_invalid_alignment']
    unit_rows=[]
    for key,c in failures_by_unit.items():
        ds,unit=key;st=status_unit[key]
        valid=st['asr_valid']+st['reference_valid'];fail=c['asr']+c['reference']
        unit_rows.append(dict(dataset=ds,unit=unit,scene=unit_info[key]['scene'],selected_hours=float(unit_info[key]['seconds'])/3600,
            asr_failed=c['asr'],reference_failed=c['reference'],total_failed=fail,
            affected_processing_records=len(failure_records_by_unit[key]),total_processing_records=record_counts_unit[key],
            source_audio_files=len(source_paths[key]),valid_alignments=valid,
            failed_rate_among_valid_or_invalid=fail/(valid+fail),
            share_of_dataset_failures=fail/(by_ds[ds]['asr']+by_ds[ds]['reference'])))
    unit_rows.sort(key=lambda r:(-r['total_failed'],r['dataset'],r['unit']))
    ds_rows=[]
    for ds in unit_totals:
        c=by_ds[ds];st=status_ds[ds];g=[r for r in unit_rows if r['dataset']==ds]
        g.sort(key=lambda r:(-r['total_failed'],r['unit']))
        total=c['asr']+c['reference'];valid=st['asr_valid']+st['reference_valid']
        accumulator=0;half=0
        for row in g:
            accumulator+=row['total_failed'];half+=1
            if accumulator>=total/2:break
        ds_rows.append(dict(dataset=ds,asr_failed=c['asr'],reference_failed=c['reference'],total_failed=total,
            symbol_only_input_failures=symbol_counts[ds],
            share_of_all_failures=total/len(rows),affected_units=len(g),selected_units=unit_totals[ds],
            affected_processing_records=sum(r['affected_processing_records'] for r in g),
            total_processing_records=record_counts[ds],
            asr_failure_rate=c['asr']/(st['asr_valid']+c['asr']) if st['asr_valid']+c['asr'] else None,
            reference_failure_rate=c['reference']/(st['reference_valid']+c['reference']) if st['reference_valid']+c['reference'] else None,
            combined_failure_rate=total/(valid+total) if valid+total else None,
            top_unit=g[0]['unit'] if g else '',top_unit_failures=g[0]['total_failed'] if g else 0,
            top_unit_share=g[0]['total_failed']/total if total else 0,
            top5_units_share=sum(r['total_failed'] for r in g[:5])/total if total else 0,
            units_for_half_failures=half,
            reference_not_run_routed=st['reference_not_run_routed_out_or_boundary_crossing'],
            asr_not_run_short=st['asr_not_run_too_short'],reference_not_run_short=st['reference_not_run_too_short']))
    ds_rows.sort(key=lambda r:(-r['total_failed'],r['dataset']))
    track_rows=[]
    for path,c in failures_by_record.items():
        m=mapping[path]
        track_rows.append(dict(dataset=m['dataset'],unit=m['unit'],record_path=path,source_audio=m['source_path'],
            channel_policy=m['channel_policy'],source_input_offset_seconds=m['offset_seconds'],
            asr_failed=c['asr'],reference_failed=c['reference'],total_failed=c['asr']+c['reference']))
    track_rows.sort(key=lambda r:(-r['total_failed'],r['dataset'],r['unit']))
    save_csv(OUT/'failure_by_dataset.csv',ds_rows)
    save_csv(OUT/'failure_by_unit.csv',unit_rows)
    save_csv(OUT/'failure_by_processing_record.csv',track_rows)
    top_unit=unit_rows[0]
    summary=dict(selection_sha256=audit['selection_sha256'],candidates_sha256=sha(OUT/'candidates.jsonl'),
        explicit_failed_items=len(rows),asr_failed=807,reference_failed=3415,
        symbol_only_inputs=len(symbol_only),symbol_only_by_dataset=dict(symbol_counts),
        affected_units=len(unit_rows),affected_processing_records=len(failed_paths),
        not_run_counts={k:sum(st[k] for st in status_ds.values()) for k in ['reference_not_run_routed_out_or_boundary_crossing','asr_not_run_too_short','reference_not_run_too_short']},
        top_unit=top_unit,by_dataset=ds_rows,top20_units=unit_rows[:20],
        unchanged_selection=True,no_model_calls=True,
        scope='Current core only. One item means one ASR-side or reference-side alignment task; not a unique clip or whole recording.',
        denominator='Failure rate = invalid_alignment/(valid+invalid_alignment); excludes empty_text and intentional not_run.',
        non_claims=['No human transcript correctness diagnosis','Counts are not removable hours; two sides and multiple tracks overlap','GLOBE zero refers to retained core after 55 earlier exclusions, not original pool'])
    (OUT/'failure_distribution.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    report=['# 当前核心选集的对齐失败分布','',
        '仅分析既有结果，无模型调用、服务启动、成员替换或指标改动。这里的“数据集”是来源名称，并非官方benchmark测试集评测。',
        '',f'明确 `invalid_alignment` 共 **4,222项**：ASR **807**、参考 **3,415**；涉及 **{len(failed_paths)}个处理记录、{len(unit_rows)}个选集单位**。一项是一次单侧对齐任务；两侧可能对应同一音频范围，不能当作4,222条独立录音。',
        '', '## 来源分布', '',
        '| 数据集 | ASR失败 | 参考失败 | 合计 | 占全部失败 | 受影响会话/选集单位 | 最集中一个单位：失败数（来源内占比） |',
        '|---|---:|---:|---:|---:|---:|---|']
    for r in ds_rows:
        report.append(f"| {r['dataset']} | {r['asr_failed']} | {r['reference_failed']} | {r['total_failed']} | {r['share_of_all_failures']:.1%} | {r['affected_units']}/{r['selected_units']} | {r['top_unit_failures']}（{r['top_unit_share']:.1%}） |")
    report+=['','会议来源按session归并多个耳麦轨道；SeniorTalk按整条对话录音；DuplexConv按原始多声道对话归并片段；儿童/方言/朗读来源按原选集短句单位。处理记录数与会议数不能混用。','',
             '## 失败率与集中程度','','| 数据集 | ASR失败率 | 参考失败率 | 前5单位占该来源失败 | 覆盖一半失败至少需多少单位 |','|---|---:|---:|---:|---:|']
    for r in ds_rows:
        report.append(f"| {r['dataset']} | {r['asr_failure_rate']:.2%} | {r['reference_failure_rate']:.2%} | {r['top5_units_share']:.1%} | {r['units_for_half_failures']} |")
    report+=['','失败率分母为该侧 `valid+invalid_alignment`，不含空文本及未执行；来源规模和长短句比例不同，不能只凭绝对数量比较模型能力。','',
             '## 失败最多的20个会话/单位','','| 来源 | 会话/单位 | ASR | 参考 | 合计 | 受影响处理记录/该单位全部处理记录 |','|---|---|---:|---:|---:|---:|']
    for r in unit_rows[:20]:
        report.append(f"| {r['dataset']} | {r['unit']} | {r['asr_failed']} | {r['reference_failed']} | {r['total_failed']} | {r['affected_processing_records']}/{r['total_processing_records']} |")
    report+=['','## 输入文本的离线检查','',
        f'明确失败项中有 **{len(symbol_only)}项**文本不含Unicode字母或数字，仅由标点、符号或空白组成（这是文本形态判定，不是听音结论）。其中SeniorTalk {symbol_counts["SeniorTalk"]}项、AMI {symbol_counts["AMI"]}项，其余来源合计{len(symbol_only)-symbol_counts["SeniorTalk"]-symbol_counts["AMI"]}项。示例为“（）”“。”“.”“@@”。应优先核对这类输入的来源标记清理及对齐状态归类，不能将它们一律视为音频质量差，也不应为凑出时间戳而强行对齐。原文本/状态尚未更改。',
        '', '## 未运行情况与处理边界','',
        '参考946项因路由排除或跨边界未运行；ASR18项、参考19项因极短音频未运行。它们不计入上述4,222项明确失败。空文本也单独记录，不当作正常句子对齐失败。原审计1,826个问题JSON还包括这些情况及无ASR片段，与本表明确失败的处理记录数不是同一口径。',
        '', 'GLOBE当前为0，是因为本选集此前已排除55条缺失ASR/参考对齐的记录；不能解释为原始GLOBE批次零问题。',
        '', '建议按来源、会话、单侧和失败原因定位，优先复核集中项；不要因一项失败直接删除整场会议。若决定替换，需要先计算片段/共同计分块级去重范围，再按来源和场景补回容量。纯对齐失败不证明转写错误；当前语音文字对导出不包含字词时间戳。',
        '', '全部可追溯明细：[来源表](failure_by_dataset.csv) · [会话/单位表](failure_by_unit.csv) · [处理记录/音轨表](failure_by_processing_record.csv) · [原4222项文本和片段清单](candidates.jsonl)。这些含内部路径/原ID的定位文件不作为对外上传标注。']
    (OUT/'failure_distribution.md').write_text('\n'.join(report)+'\n')
    print(json.dumps({k:summary[k] for k in ['explicit_failed_items','affected_units','affected_processing_records','symbol_only_inputs']},ensure_ascii=False))


if __name__=='__main__':main()
