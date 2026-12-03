"""Export the accepted composition without inference or source modifications.

Run with Python 3; paths are rooted at the existing /data/lsr/dataflow project.
Membership is read from the frozen selection, never selected again by score.
"""
import collections
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path('/data/lsr/dataflow')
BASE = ROOT / 'evidence/capacity'
COMPOSITION = BASE / 'benchmark_composition'
OUT = COMPOSITION / 'reproduction'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    sources = {}

    def register(path):
        path = Path(path)
        value = file_hash(path)
        assert str(path) not in sources or sources[str(path)] == value
        sources[str(path)] = value
        return value

    def load(path):
        register(path)
        return json.loads(Path(path).read_text())

    def rows(path):
        register(path)
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

    verification = load(COMPOSITION / 'ami_complete_verification.json')
    result = load(COMPOSITION / 'ami_complete.json')
    assert file_hash(COMPOSITION / 'ami_complete.json') == verification['results_sha256']
    selected_path = COMPOSITION / 'ami_complete_multi_hours_margin_selected.jsonl'
    assert file_hash(selected_path) == verification['selected_sha256']
    selected = rows(selected_path)
    catalogue = load(COMPOSITION / 'balanced_catalogue.json')
    snapshot = load(COMPOSITION / 'ami_complete_snapshot.json')
    assert file_hash(COMPOSITION / 'balanced_catalogue.json') == snapshot['original_catalogue_sha256']
    assert file_hash(COMPOSITION / 'ami_complete_snapshot.json') == result['snapshot_sha256']
    expected_sources = {}
    for mapping in [catalogue['source_sha256'], snapshot['source_hashes'],
                    load(COMPOSITION / 'current_bilingual_catalogue.json')['source_sha256']]:
        for path, sha in mapping.items():
            assert path not in expected_sources or expected_sources[path] == sha
            expected_sources[path] = sha
    for path, sha in expected_sources.items():
        assert register(path) == sha, path
    target = result['scenarios']['multi_hours_margin']
    assert [x['id'] for x in selected] == target['selected_ids']
    units = [dict(x, id=x['dataset'] + '/FULL_TEST') for x in catalogue['fixed']] + selected
    unit_lookup = {x['id']: x for x in units}
    assert len(unit_lookup) == len(units)

    # Each entry points to the original input line and its existing evaluated record.
    jobs = []
    group_ids = collections.defaultdict(dict)
    for x in selected:
        for sid in x.get('sample_ids', []):
            assert sid not in group_ids[x['dataset']]
            group_ids[x['dataset']][sid] = x['id']
    singles = [
        ('aishell1', BASE/'official_benchmarks/aishell1_test/input.jsonl',
         BASE/'official_benchmarks/aishell1_test/sed_evaluation', True),
        ('librispeech_test-clean', BASE/'official_benchmarks/librispeech_test/test-clean/input.jsonl',
         BASE/'official_benchmarks/librispeech_test/test-clean', True),
        ('librispeech_test-other', BASE/'official_benchmarks/librispeech_test/test-other/input.jsonl',
         BASE/'official_benchmarks/librispeech_test/test-other', True),
        ('childmandarin_test', BASE/'official_benchmarks/childmandarin_test/input.jsonl',
         BASE/'official_benchmarks/childmandarin_test', False),
        ('kespeech_mandarin', BASE/'kespeech_mirror_test/evaluation/input.jsonl',
         BASE/'kespeech_mirror_test/evaluation', False),
        ('kespeech_dialect', BASE/'kespeech_mirror_test/evaluation/input.jsonl',
         BASE/'kespeech_mirror_test/evaluation', False),
    ]
    for ds, inp, base, full in singles:
        found = set()
        for i, r in enumerate(rows(inp)):
            rid = r['recording_id']
            if not full and rid not in group_ids[ds]:
                continue
            found.add(rid)
            uid = ds + '/FULL_TEST' if full else group_ids[ds][rid]
            folder = base/'batches'/f'{i//100:03d}'
            jobs.append((uid, inp, i+1, r, folder/'recordings'/(digest([r['dataset'], rid])+'.json'), folder))
        assert len(found) == (unit_lookup[ds+'/FULL_TEST']['samples'] if full else len(group_ids[ds]))
        for path in [base/'protocol.json', base.parent/'protocol.json', base/'verification.json',
                     base/'acquisition.json', base/'integrity.json']:
            if path.exists(): register(path)

    plans = {}
    for folder in ['five_benchmarks_sed', 'local_meeting_sed_validation',
                   'official_benchmarks/seniortalk_test/evaluation',
                   'official_benchmarks/ami_test/evaluation']:
        base = BASE/folder
        plans[folder] = (base, {j['id']: j for j in load(base/'plan.json')['jobs']})
    for x in selected:
        if x['scene'] != 'multi': continue
        ds = x['dataset']
        folder = ('local_meeting_sed_validation' if ds == 'alimeeting_near' else
                  'official_benchmarks/seniortalk_test/evaluation' if ds == 'seniortalk_test' else
                  'official_benchmarks/ami_test/evaluation' if ds == 'ami_official_test' else
                  'five_benchmarks_sed')
        base, plan = plans[folder]
        track_ids = x.get('tracks', [x['id'].split('/')[-1]])
        for track_id in track_ids:
            job = plan[track_id]
            inp = Path(job['input'])
            rs = rows(inp)
            assert len(rs) == 1
            r = rs[0]
            folder = base/'tracks'/track_id
            files = list((folder/'recordings').glob('*.json'))
            assert len(files) == 1
            assert len(r['references']) == job['references']
            jobs.append((x['id'], inp, 1, r, files[0], folder))

    counters = collections.defaultdict(lambda: {m:dict(errors=0, reference_units=0) for m in ['cer','wer']})
    membership = collections.defaultdict(list)
    seen = set()
    fields = ['composition_dataset','unit_id','recording_id','session_id','speaker_id',
              'official_split','audio_path','audio_sha256_recorded','duration_seconds',
              'reference_count','input_path','input_line','result_path']
    ref_fields = ['composition_dataset','unit_id','recording_id','reference_id','speaker_id',
                  'start_sec','end_sec','text','source_input_path','source_input_line']
    segment_fields = ['composition_dataset','unit_id','recording_id','segment_id','start_sec',
                      'end_sec','transcript','retry_triggered','audio_path']
    reference_count = segment_count = 0
    with (OUT/'recordings.jsonl').open('w') as manifest, \
         (OUT/'recordings.csv').open('w', newline='', encoding='utf-8-sig') as csvfile, \
         (OUT/'references.csv').open('w', newline='', encoding='utf-8-sig') as reffile, \
         (OUT/'segments.csv').open('w', newline='', encoding='utf-8-sig') as segfile:
        writer = csv.DictWriter(csvfile, fieldnames=fields); writer.writeheader()
        refwriter = csv.DictWriter(reffile, fieldnames=ref_fields); refwriter.writeheader()
        segwriter = csv.DictWriter(segfile, fieldnames=segment_fields); segwriter.writeheader()
        for index, (uid, inp, line, r, result_path, folder) in enumerate(jobs):
            unit = unit_lookup[uid]; ds = unit['dataset']; rid = r['recording_id']
            assert (r['dataset'], rid) not in seen
            seen.add((r['dataset'], rid))
            v = load(result_path)
            assert v['dataset'] == r['dataset'] and v['recording_id'] == rid
            assert v['annotations']['sed']['status'] == 'valid'
            for f in ['verification.json', 'manifest.json']:
                path = folder/f
                if path.exists() and str(path) not in sources: register(path)
            assert Path(r['audio_path']).is_file()
            recorded_hash = r.get('source_audio_sha256', r.get('audio_sha256', r.get('normalized_source_sha256')))
            assert recorded_hash and recorded_hash == v['source_sha256'], (uid, rid)
            duration = v['signal_diagnostics']['duration_seconds']
            refs = r.get('references')
            if refs is None:
                assert len(v['references']) == 1 and v['references'][0]['text'] == r['text']
                refs = [dict(id='reference', start_seconds=0, end_seconds=duration,
                             speaker_id=r.get('speaker_id',''), text=r['text'])]
            else:
                assert [(a['id'],a['text']) for a in refs] == [(a['id'],a['text']) for a in v['references']]
            metric = {m:{k:sum(block['scores']['normalized'][m][k] for block in v['blocks'])
                         for k in ['errors','reference_units']} for m in ['cer','wer']}
            for m in metric:
                for k in metric[m]: counters[uid][m][k] += metric[m][k]
            flat = dict(composition_dataset=ds,unit_id=uid,recording_id=rid,
                        session_id=r.get('session_id',''),speaker_id=r.get('speaker_id',r.get('target_speaker','')),
                        official_split=r.get('official_split',r.get('mirror_split','')),
                        audio_path=r['audio_path'],audio_sha256_recorded=recorded_hash,
                        duration_seconds=duration,reference_count=len(refs),input_path=str(inp),
                        input_line=line,result_path=str(result_path))
            writer.writerow(flat)
            manifest.write(json.dumps(dict(flat, input_record=r, result_sha256=sources[str(result_path)],
                input_file_sha256=sources[str(inp)], counts=metric, strategy=v['strategy'],
                target_scopes_samples=v['scopes'], asr_scopes_samples=v['asr_scopes'],
                skipped_intervals=v['skipped_intervals'],sample_rate_hz=16000),ensure_ascii=False)+'\n')
            membership[uid].append(flat)
            for ref in refs:
                refwriter.writerow(dict(composition_dataset=ds,unit_id=uid,recording_id=rid,
                    reference_id=ref['id'],speaker_id=ref.get('speaker_id',''),
                    start_sec=ref['start_seconds'],end_sec=ref['end_seconds'],text=ref['text'],
                    source_input_path=str(inp),source_input_line=line))
                reference_count += 1
            for seg in v['segments']:
                segwriter.writerow(dict(composition_dataset=ds,unit_id=uid,recording_id=rid,
                    segment_id=seg['id'],start_sec=seg['start_sample']/16000,end_sec=seg['end_sample']/16000,
                    transcript=seg['transcript'],retry_triggered=seg.get('retry_triggered',False),
                    audio_path=seg.get('audio_path','')))
                segment_count += 1
            if index % 5000 == 0: print('Exported', index+1, '/', len(jobs), flush=True)

    for uid, x in unit_lookup.items():
        for m in ['cer','wer']:
            for k in ['errors','reference_units']: assert counters[uid][m][k] == x['counts'][m][k], (uid,m,k)
        group = membership[uid]
        hours = (max(r['duration_seconds'] for r in group) if x['scene']=='multi' else
                 sum(r['duration_seconds'] for r in group))/3600
        assert abs(hours-x['hours']) < 1e-8, (uid,hours,x['hours'])
        if x.get('sample_ids') is not None:
            assert {r['recording_id'] for r in group} == set(x['sample_ids'])
    for lang, metric in [('zh','cer'),('en','wer')]:
        actual = {k:sum(counters[x['id']][metric][k] for x in units if x['language']==lang)
                  for k in ['errors','reference_units']}
        for k,v in actual.items(): assert v == target['by_language'][lang][metric][k]
    assert abs(sum(x['hours'] for x in units)-target['total_hours']) < 1e-8

    (OUT/'units.jsonl').write_text(''.join(json.dumps(dict(x,recording_ids=[r['recording_id'] for r in membership[x['id']]]),ensure_ascii=False)+'\n' for x in units))
    meetings = [x for x in units if x['scene']=='multi']
    with (OUT/'meetings.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['dataset','session_id','hours','tracks','references','recording_ids'])
        w.writeheader()
        for x in meetings:
            rs=membership[x['id']]
            w.writerow(dict(dataset=x['dataset'],session_id=x['session_id'],hours=x['hours'],tracks=len(rs),
                            references=sum(r['reference_count'] for r in rs),recording_ids=json.dumps([r['recording_id'] for r in rs],ensure_ascii=False)))
    register(Path(__file__))
    (OUT/'source_hashes.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2)+'\n')
    by_dataset = {}
    for ds in target['by_dataset']:
        us=[x for x in units if x['dataset']==ds]; rs=[r for x in us for r in membership[x['id']]]
        by_dataset[ds]=dict(units=len(us),recordings=len(rs),references=sum(r['reference_count'] for r in rs),hours=sum(x['hours'] for x in us))
    report = ['# 当前benchmark逐样本复现清单','',
        '固定方案：44.9223602951小时；中文CER 3.7998%，英文WER 3.7543%，整体CER 2.5639%。本清单直接展开已选方案，不重新筛选样本。源参考和SED排除项均保留。', '',
        '## 来源与实际取用范围','',
        '| 数据集 | 取用单位数 | 音频短句/音轨数 | 参考片段数 | 小时 |', '|---|---:|---:|---:|---:|']
    for ds,v in by_dataset.items():report.append(f"| {ds} | {v['units']} | {v['recordings']} | {v['references']} | {v['hours']:.4f} |")
    report += ['', 'AISHELL-1、LibriSpeech test-clean、test-other分别完整取用7,176、2,620、2,939条；三者的每条ID也已展开。儿童2,226条（24位说话人）；KeSpeech普通话2,804条（1,183个说话人组），方言1,776条（258个说话人组）。KeSpeech普通话与方言组可能包含同一说话人，但录音ID没有重复。', '',
        '## 会议和对话：逐场及逐音轨','',
        '每场保留所列全部已评测音轨及其全部参考。按会话时间线计一次时长；目标说话人轨仅在冻结输入所指定的官方发言范围处理，不能理解为所有耳麦整轨不分范围转写。', '']
    for ds in dict.fromkeys(x['dataset'] for x in meetings):
        report += [f'### {ds}', '', '| 完整会话ID | 小时 | 音轨数 | 参考片段数 | 入选录音/音轨ID |', '|---|---:|---:|---:|---|']
        for x in meetings:
            if x['dataset']!=ds:continue
            rs=membership[x['id']]
            report.append(f"| {x['session_id']} | {x['hours']:.4f} | {len(rs)} | {sum(r['reference_count'] for r in rs)} | "+'<br>'.join('`'+r['recording_id']+'`' for r in rs)+' |')
        report.append('')
    children=[x['speaker_id'] for x in units if x['dataset']=='childmandarin_test']
    report += ['## 短句子集与文件说明','', 'ChildMandarin入选说话人：'+', '.join(children)+'。每位保留所选test中该说话人的全部短句。', '',
        '- [recordings.csv](recordings.csv)：全部短句及会议音轨的ID、音频路径、参考条数、源输入行号和评测结果路径，可直接用表格软件筛选。',
        '- [recordings.jsonl](recordings.jsonl)：上述信息以及逐条完整原输入（含参考文本/时间/来源元数据）、原结果哈希、归一化错误计数、处理范围、SED跳过范围。',
        '- [references.csv](references.csv)：全部参考片段的录音ID、参考ID、说话人、秒级起止及原评测输入文本。参考的唯一键是数据集＋录音ID＋参考ID。',
        '- [segments.csv](segments.csv)：pipeline输出的切片边界、转写和条件重试标记，切片ID应与录音ID联合使用；SED跳过范围另见recordings.jsonl。',
        '- [meetings.csv](meetings.csv)：27场对话/会议的会话ID、音轨列表及去重时长。',
        '- [units.jsonl](units.jsonl)：完整测试集/说话人组/整场会话的分组清单与全部录音ID。',
        '- [source_hashes.json](source_hashes.json)：源输入、评测结果、计划、模型/流程冻结manifest等文件的SHA256；路径保留本机绝对路径。',
        '- [verification.json](verification.json)：分组与总计数、时长、覆盖和输出哈希核验。', '',
        '## 复现方式与口径','',
        '1. 按recordings.jsonl逐行读取input_record；不按CER重新筛选，不改变参考。迁移机器时映射audio_path及相关本地路径，保留ID、参考、声道和目标说话人范围。',
        '2. 按每条result_path所在批次/音轨目录的manifest.json及source_hashes.json关联的plan.json或protocol.json恢复当时的模型版本、SED、切分、重试和归一化配置。不同历史评测入口分别保留，不假定当前环境文件等同于冻结配置。',
        '3. 若仅复算已有成绩，按recordings.jsonl中的counts累加errors与reference_units，中文用CER、英文用WER；全体CER也按字符数微平均，不平均百分比。所有参考均计分，SED跳过仍保留删除错误。',
        '4. 可运行`python /data/lsr/dataflow/scripts/benchmark_evaluation/export_composition_membership.py`从现有冻结证据重新生成并校验这些文件；不会调用ASR或重新下载数据。', '',
        '时间统一以秒表示，区间采用[start_sec, end_sec)；scopes_samples使用16kHz采样点。音频哈希沿用已核验的评测/获取记录，本次核查音频路径存在并与结果的源哈希一致，没有重新读取所有音频计算哈希。', '',
        'AISHELL-4和AliMeeting原始划分为train，本项目作为开发验证子集；RAMC原始划分逐条见official_split。KeSpeech是镜像test，尚未独立核对官方Tasks划分。AMI为Full-ASR eval中的ES2004b；ChildMandarin和SeniorTalk使用官方test子集。原始数据源的拼写（如SICHAUN、HUWEI）保持不变。', '',
        '该清单属于依据已有结果选择的自建开发组合，不能替代各完整test的独立成绩。当前清单用于准确重复选取范围和复算结果；重新推理的逐字一致性还取决于冻结运行环境及服务端实现。', '']
    (OUT/'README.md').write_text('\n'.join(report))
    outputs={p.name:file_hash(p) for p in OUT.iterdir() if p.is_file() and p.name!='verification.json'}
    check=dict(status='passed',recordings=len(jobs),references=reference_count,asr_segments=segment_count,
               meetings=len(meetings),meeting_tracks=sum(len(membership[x['id']]) for x in meetings),
               by_dataset=by_dataset,total_hours=sum(x['hours'] for x in units),
               unit_counts_match_frozen_selection=True,full_input_membership_verified=True,
               source_references_preserved=True,sed_valid_for_all_recordings=True,
               audio_files_exist=True,audio_hash_scope='Recorded source hashes compared to evaluated results; no new full audio rehash.',
               source_files_hashed=len(sources),output_sha256=outputs)
    (OUT/'verification.json').write_text(json.dumps(check,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(check,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
