"""Read existing evidence only; export the current production candidate pool."""
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path('/data/lsr/dataflow')
CAP = ROOT/'evidence/capacity'
OUT = CAP/'production_1000h'
sources = {}


def read(path):
    path = Path(path)
    raw = path.read_bytes()
    sources[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def lines(path):
    path = Path(path)
    raw = path.read_bytes()
    sources[str(path)] = hashlib.sha256(raw).hexdigest()
    return [json.loads(s) for s in raw.splitlines() if s.strip()]


def add_metrics(target, metrics):
    for unit in ('wer', 'cer'):
        value = metrics['selected/normalized/'+unit]
        target[unit]['errors'] += value['errors']
        target[unit]['reference_units'] += value['reference_units']


def blank():
    return {u: dict(errors=0, reference_units=0) for u in ('wer', 'cer')}


def full_metrics(path):
    summary = read(path)
    groups = summary['full_scope_diagnostic_groups']
    # Exclude ALL and overlap/no_overlap diagnostics to avoid counting twice.
    selected = [v['metrics'] for k, v in groups.items()
                if not k.startswith('ALL/') and len(k.split('/')) == 4]
    assert len(selected) == 1, path
    return selected[0]


inventory = read(OUT/'inventory.json')['sources']
with (OUT/'exclusions.csv').open(encoding='utf-8-sig') as stream:
    exclusions = {(r['dataset'], r['id']) for r in csv.DictReader(stream)}
sources[str(OUT/'exclusions.csv')] = hashlib.sha256((OUT/'exclusions.csv').read_bytes()).hexdigest()
rows = []


def append(name, hours, metrics=None, note='', state='processed'):
    if metrics:
        for value in metrics.values():
            assert value['reference_units'] > 0
            value['rate'] = value['errors']/value['reference_units']
    rows.append(dict(dataset=name, hours=hours, metrics=metrics, note=note, state=state))


def simple(name, folder, metric_key='metrics', note=''):
    s = read(OUT/folder/'summary.json')
    counts = blank()
    add_metrics(counts, s[metric_key])
    append(name, s['completed_input_hours'], counts, note)


emilia = blank()
hours = 0
for folder in ('emilia_b00001_processing', 'emilia_remaining_processing'):
    s = read(CAP/folder/'summary.json')
    assert s['pending_clips'] == 0
    hours += s['processed_hours']
    add_metrics(emilia, s['metrics'])
assert abs(hours - inventory['emilia/zh']['disposition_seconds']['available']/3600) < 1e-6
append('Emilia（中文）', hours, emilia, '历史无SED；机器参考；沿用历史计分')
simple('ChildMandarin', 'childmandarin_processing')
simple('KeSpeech（train方言）', 'kespeech_processing')
s = read(CAP/'duplexconv_bulk_sed_recovery/summary.json')
m = blank()
add_metrics(m, s['full_scope_diagnostic_metrics'])
append('DuplexConv', s['processed_timeline_hours'], m, '全参考诊断；机器辅助参考；含混合/未知语言')
s = read(OUT/'seniortalk_processing/summary.json')
m = blank()
for key in ('timed_reference_metrics', 'untimed_whole_recording_metrics'):
    add_metrics(m, s[key])
append('SeniorTalk', s['completed_input_hours'], m,
       '合并有时间参考与6条无有效时间参考的整录音诊断；时间异常仍需复核')

# Split the Chinese meeting aggregate by dataset using original job evidence.
folder = OUT/'zh_meeting_processing'
plan = read(folder/'plan.json')
counts = defaultdict(blank)
for job in plan['jobs']:
    add_metrics(counts[job['dataset']], full_metrics(folder/'jobs'/job['id']/'summary.json'))
summary = read(folder/'summary.json')
for ds, label in [('aishell4', 'AISHELL-4'), ('alimeeting', 'AliMeeting（近场）')]:
    append(label, summary['by_dataset'][ds]['completed_hours'], counts[ds],
           '会议时间线计一次，原有复用会议已包含')
for unit in ('cer', 'wer'):
    for key in ('errors', 'reference_units'):
        assert sum(m[unit][key] for m in counts.values()) == summary['metrics']['selected/normalized/'+unit][key]

# Existing meeting pool: filter the inventory exclusions before aggregating.
old_plan = read(CAP/'five_benchmarks_sed/plan.json')
old_counts = {}
old_sessions = {}
for ds in ('magicdata_ramc', 'ami', 'icsi'):
    inv = inventory[ds+'/local_train_candidates']
    records = lines(inv['source_manifests'][0])
    eligible = {}
    for record in records:
        sid = record.get('session_id', record.get('meeting_id'))
        if (ds, sid) not in exclusions:
            eligible[sid] = record['duration_seconds']
    assert abs(sum(eligible.values()) - inv['disposition_seconds']['available']) < 1e-5
    m = blank()
    seen = set()
    for job in old_plan['jobs']:
        if job['dataset'] != ds:
            continue
        sid = job['id'].split('__', 1)[1]
        if ds in ('ami', 'icsi'):
            sid = sid.split('_', 1)[0]
        if sid not in eligible:
            continue
        seen.add(sid)
        add_metrics(m, full_metrics(CAP/'five_benchmarks_sed/tracks'/job['id']/'summary.json'))
    assert seen == set(eligible), (ds, seen, set(eligible))
    old_counts[ds] = m
    old_sessions[ds] = eligible
append('MagicData-RAMC', sum(old_sessions['magicdata_ramc'].values())/3600,
       old_counts['magicdata_ramc'], '仅排除benchmark/封存后的20场')

simple('LibriSpeech（train）', 'librispeech_processing', 'full_reference_diagnostic_metrics')
s = read(ROOT/'data_registry/globe/processing_20261029/summary.json')
assert s['completed'] == s['total'] == 5237
append('GLOBE', s['processed_audio_hours'],
       dict(wer=dict(errors=s['word_errors'], reference_units=s['reference_words']),
            cer=dict(errors=s['character_errors'], reference_units=s['reference_characters'])),
       '历史无SED，历史基础计分，待补当前SED流程', state='historical_needs_sed')

# Only complete new AMI meetings: exclude all tracks of the two incomplete meetings.
folder = OUT/'ami_processing'
plan = read(folder/'plan.json')
blocked = {r['track'].split('.')[0] for r in read(folder/'summary.json')['source_blocked_tracks']}
complete = {sid: v for sid, v in plan['meetings'].items() if sid not in blocked}
assert len(complete) == 83
assert not (set(complete) & set(old_sessions['ami']))
m = old_counts['ami']
for job in plan['jobs']:
    if job['session_id'] in complete:
        add_metrics(m, full_metrics(folder/'jobs'/job['id']/'summary.json'))
hours = (sum(v['seconds'] for v in complete.values()) + sum(old_sessions['ami'].values()))/3600
append('AMI（完整会议）', hours, m, '83场新增+10场既有；两场不完整会议全部排除后重算')
append('ICSI', sum(old_sessions['icsi'].values())/3600, old_counts['icsi'])

# User excluded AISHELL-1 and WenetSpeech from this production pool.

def display(row):
    m = row['metrics']
    if m is None:
        return '待统一处理/评测'
    suffix = '（历史）' if row['dataset'] in ('Emilia（中文）', 'GLOBE') else ''
    return f"{m['wer']['rate']:.2%} / {m['cer']['rate']:.2%}"+suffix

primary = [r for r in rows if r['state'] != 'reserve_needs_pipeline']
totals = dict(primary_candidate_hours=sum(r['hours'] for r in primary),
              reserve_candidate_hours=sum(r['hours'] for r in rows if r not in primary),
              english_meeting_hours=sum(r['hours'] for r in rows if r['dataset'] in ['AMI（完整会议）', 'ICSI']),
              english_single_hours=sum(r['hours'] for r in rows if r['dataset'] in ['LibriSpeech（train）', 'GLOBE']))
result = dict(updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
              scope='Current zh/en 1000h production candidate pool; not a final quality-accepted selection',
              metric_policy='WER / CER, micro-average errors/reference units, selected normalized full reference; historical exceptions explicit',
              rows=rows, totals=totals, evidence_sha256=sources)
(OUT/'current_pool.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
with (OUT/'current_pool.csv').open('w', encoding='utf-8-sig', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['数据集名称', '时长（小时）', 'WER / CER'])
    writer.writerows((r['dataset'], f"{r['hours']:.2f}", display(r)) for r in rows)
table = '| 数据集名称 | 时长（小时） | WER / CER |\n|---|---:|---:|\n'
table += '\n'.join(f"| {r['dataset']} | {r['hours']:.2f} | {display(r)} |" for r in rows)
capacity = ROOT/'data_registry/CAPACITY.md'
text = capacity.read_text()
start, end = '<!-- current-production-pool -->', '<!-- /current-production-pool -->'
section = f"""{start}
## 1000小时生产候选池：当前汇总

更新：{result['updated_at']}。KeSpeech已完成318/318批、31,765条、50.008591小时；下载缺口已补齐。主候选池{totals['primary_candidate_hours']:.6f}小时；用户已排除AISHELL-1/WenetSpeech，不再列作备选，源文件保留。不是最终验收合格小时，也未冻结1000小时选集。英文单人含GLOBE历史结果共{totals['english_single_hours']:.6f}小时；完整英文会议{totals['english_meeting_hours']:.6f}小时已获用户接受，不再补至60小时。儿童按用户接受的32.46小时保留。

{table}

WER在前、CER在后。除明确标注历史项外，使用selected/normalized完整参考微平均；不是按时长平均，也不是benchmark成绩。DuplexConv用全参考诊断，未以SED筛后分母代表全部130小时；来源机器辅助参考需人工核验。Emilia为用户允许复用的历史无SED结果，机器参考；GLOBE已有5237条历史处理，未见当前SED重处理。SeniorTalk合并92条有时间参考与6条时间异常的整录音诊断，后者仍需复核。AMI按93场完整会议重算，排除EN2005a/TS3007c的全部音轨，因此数值不同于原338轨summary；RAMC仅统计排除benchmark/封存后的20场，不能引用33场全开发集指标。会议时间线只计一次；旧Child/老人/LibriSpeech/中文会议复用项不额外相加。

原约450+125+125+180+60小时配比合计940小时；需要最终1000小时选集时仍需分配新增60小时及执行质量筛选。儿童/老人/方言属于场景配额内部，不额外累加。otoSpeech英文对话、韩法语库存不属于现行中英单人/对话/会议规划；完整test/benchmark/封存音频不计入。

[三列CSV](../evidence/capacity/production_1000h/current_pool.csv) · [计数和来源哈希](../evidence/capacity/production_1000h/current_pool.json)。生成脚本scripts/candidate_acquisition/summarize_production_pool.py仅汇总已有证据，不启动推理，不改原结果。
{end}
"""
if start in text:
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    text = before+section+after
else:
    text = section+'\n'+text
capacity.write_text(text)
print(table)
print(json.dumps(totals, ensure_ascii=False))
