"""Use MOSS speaker times with the frozen independent-speaker segmentation pipeline."""
import collections
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

import speaker_turns as st
from run import overlap_intervals
from resegment import metric

ROOT=st.ROOT
OUT=ROOT/'evidence/capacity/aishell4_moss'


def publish(stage,done=0,total=0,error=None,summary=None):
    st.save(OUT/'status.json',{'updated_at':st.now(),'stage':stage,'processed_segments':done,'total_segments':total,
                            'pid':os.getpid(),'recording_id':st.RID,'error':error})
    begin,end='<!-- aishell4-moss -->','<!-- /aishell4-moss -->'
    block=f'''{begin}
## AISHELL-4 第一场 MOSS 说话人时间轴试验

更新时间：{st.now()}；状态 `{stage}`；新片段 {done}/{total}。
仅会话 `{st.RID}`，复用原 ch0 normalization、VAD/信号诊断、SED。MOSS 0.9B 整场联合转写/说话人推理一次；其原生文字保留，但切片后评分继续用同一 Qwen ASR，不把 MOSS 文字替代参考或混入对照。
沿用每说话人独立合并 ≤0.3s 断裂、至多 0.15s 上下文、25s 长度上限；他人加入/退出不切断当前人。没有文本驱动的身份映射或阈值调优。
全部官方参考保留；原官方切片、pyannote、MOSS 的最终比较使用三方共同的每说话人时间块，同参考同分母。前两轮原结果、人审、封存集保持不变。

[实时进度](../evidence/capacity/aishell4_moss/status.json) · [MOSS 原生推理进度](../evidence/capacity/aishell4_moss/moss_status.json) · [日志](../evidence/capacity/aishell4_moss/processing.log) · [三方统计](../evidence/capacity/aishell4_moss/three_way_summary.json)
'''
    if error:block+='\n错误：'+error+'\n'
    block+=end
    p=ROOT/'data_registry/CAPACITY.md'
    with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);text=p.read_text()
        if begin in text:text=text[:text.index(begin)]+block+text[text.index(end)+len(end):]
        else:
            i=text.index('<!-- aishell4-speaker-turns -->');text=text[:i]+block+'\n\n'+text[i:]
        text=re.sub(r'^最后修改：.*$',f'最后修改：{st.now()}（北京时间）。',text,count=1,flags=re.M)
        lines=text.splitlines()
        for i,line in enumerate(lines):
            if line.startswith('| zh07 |'):
                cols=line.split('|');cols[4]=cols[4].split(' 第一场 MOSS：')[0].rstrip()+f' 第一场 MOSS：{stage}（{done}/{total}），见最新章节。 '
                lines[i]='|'.join(cols);break
        tmp=p.with_suffix('.md.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(p)


def validate_moss(raw,parsed,duration):
    # Independently check that the tolerant upstream parser did not drop malformed spans.
    pattern=re.compile(r'\[(\d+(?:\.\d+)?)\]\[(S\d+)\](.*?)\[(\d+(?:\.\d+)?)\]',re.S)
    matches=list(pattern.finditer(raw));cursor=0;unparsed=[]
    for m in matches:
        if raw[cursor:m.start()].strip():unparsed.append(raw[cursor:m.start()])
        cursor=m.end()
    if raw[cursor:].strip():unparsed.append(raw[cursor:])
    if unparsed or len(matches)!=len(parsed):raise ValueError('MOSS parse mismatch/unparsed content; raw evidence retained')
    for m,s in zip(matches,parsed):
        assert (float(m[1]),float(m[4]),m[2],m[3].strip())==(s['start'],s['end'],s['speaker'],s['text'])
        if not 0<=s['start']<s['end']<=duration+.05:raise ValueError(f'Invalid MOSS timestamp: {s["start"]}, {s["end"]}')
    if not parsed:raise ValueError('Empty MOSS prediction')


def compare_three():
    old=sorted([json.loads(p.read_text()) for p in (st.BASE/'rows/aishell4').glob(st.RID+'*.json')],key=lambda r:(r['start_sample'],r['sample_id']))
    datasets={};maps={}
    for name,folder in [('pyannote',ROOT/'evidence/capacity/aishell4_speaker_turns'),('moss',OUT)]:
        datasets[name]=[json.loads(p.read_text()) for p in (folder/'rows').glob('*.json')]
        maps[name]=json.loads((folder/'speaker_mapping.json').read_text())['mapping']
    tracks={r['speaker_id'] for r in old}
    for name,rs in datasets.items():tracks|={maps[name].get(r['predicted_speaker'],name+':unmapped:'+r['predicted_speaker']) for r in rs}
    totals=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(collections.Counter)))
    blocks=[];seen=collections.defaultdict(list)
    for speaker in sorted(tracks):
        items=[]
        for r in old:
            if r['speaker_id']==speaker:items.append((r['start_sample'],r['end_sample'],'official',r))
        for name,rs in datasets.items():
            for r in rs:
                if maps[name].get(r['predicted_speaker'],name+':unmapped:'+r['predicted_speaker'])==speaker:items.append((r['start_sample'],r['end_sample'],name,r))
        groups=[]
        for a,b,name,r in sorted(items,key=lambda x:(x[0],x[1],x[2])):
            if not groups or a>groups[-1]['end']:groups.append({'start':a,'end':b,'official':[],'pyannote':[],'moss':[]})
            g=groups[-1];g['end']=max(g['end'],b);g[name].append(r)
        for g in groups:
            for name in ['official','pyannote','moss']:
                g[name].sort(key=lambda r:(r['start_sample'],r.get('sample_id',r.get('segment_id'))))
                seen[name]+=[r['sample_id'] if name=='official' else r['segment_id'] for r in g[name]]
            ref=' '.join(r['reference_lexical'] for r in g['official'])
            hyps={name:' '.join(r['transcript'] for r in g[name]) for name in ['official','pyannote','moss']}
            scores={stage:{name:metric(ref,hyp,rules) for name,hyp in hyps.items()} for stage,rules in [('baseline',False),('rules',True)]}
            for stage,versions in scores.items():
                for name,metrics in versions.items():
                    for m,v in metrics.items():totals[stage][name][m].update(errors=v['errors'],reference_units=v['reference_units'],blocks=1)
            blocks.append({'block_id':len(blocks),'speaker':speaker,'start_seconds':g['start']/16000,'end_seconds':g['end']/16000,
                           'reference':ref,'hypotheses':hyps,'scores':scores})
    assert sorted(seen['official'])==sorted(r['sample_id'] for r in old)
    for name,rs in datasets.items():assert sorted(seen[name])==sorted(r['segment_id'] for r in rs)
    for stage,versions in totals.items():
        for name,metrics in versions.items():
            for m,v in metrics.items():v['rate']=v['errors']/v['reference_units'] if v['reference_units'] else None
        for m in ['cer','wer']:assert len({v[m]['reference_units'] for v in versions.values()})==1
    with (OUT/'three_way_comparison.jsonl').open('w') as f:
        for b in blocks:f.write(json.dumps(b,ensure_ascii=False,allow_nan=False)+'\n')
    result={'updated_at':st.now(),'blocks':len(blocks),'metrics':totals,'official_reference_rows':len(old),
            'pyannote_segments':len(datasets['pyannote']),'moss_segments':len(datasets['moss']),
            'all_sources_counted_once':True,'same_reference_denominators':True,
            'note':'New three-way temporal grouping; compare these columns only, not older pairwise or global blocks.'}
    st.save(OUT/'three_way_summary.json',result)
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'orchestrator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous=ROOT/'evidence/capacity/aishell4_speaker_turns'
    protected={str(p):st.sha(p) for p in previous.rglob('*') if p.is_file() and p.suffix in ['.json','.jsonl','.html','.TextGrid']}
    st.freeze(OUT/'previous_experiment_hashes.json',protected)
    publish('MOSS_whole_meeting_inference')
    if not (OUT/'moss_status.json').exists() or json.loads((OUT/'moss_status.json').read_text()).get('stage')!='complete':
        with (OUT/'moss_inference.log').open('ab') as log:
            child=subprocess.Popen(['/data/lsr/miniconda3/envs/moss-transcribe-diarize/bin/python','-B',str(Path(__file__).with_name('moss_infer.py'))],
                                   cwd='/data/lsr/MOSS-Transcribe-Diarize',stdout=log,stderr=subprocess.STDOUT)
            st.save(OUT/'moss_process.json',{'pid':child.pid})
            while child.poll() is None:time.sleep(5)
            if child.returncode:raise RuntimeError('MOSS inference failed; see moss_status.json and moss_inference.log')
    rec=json.loads((st.BASE/'recordings/aishell4'/f'{st.RID}.json').read_text())
    raw=json.loads((OUT/'moss_raw.json').read_text());parsed=json.loads((OUT/'moss_parsed.json').read_text())
    validate_moss(raw['text'],parsed,rec['duration_seconds'])
    prior=json.loads(st.DIAG.read_text())
    segs=[{'start':s['start'],'end':min(s['end'],rec['duration_seconds']),'speaker':s['speaker']} for s in parsed]
    annotations={'recording_id':st.RID,'normalized_audio_path':rec['normalized_audio_path'],
        'normalized_audio_sha256':rec['normalized_audio_sha256'],'diarization':{'model':'MOSS-Transcribe-Diarize','segments':segs},
        'predicted_overlap_intervals':overlap_intervals(segs),'sed_events':prior['sed_events'],
        'moss_raw_sha256':st.sha(OUT/'moss_raw.json'),'moss_protocol_sha256':st.sha(OUT/'moss_protocol.json'),
        'source_code_sha256':st.sha(__file__)}
    st.freeze(OUT/'annotations.json',annotations)
    st.OUT=OUT;st.AUDIO=ROOT/'datasets/aishell4/moss_speaker_turns'/st.RID;st.DIAG=OUT/'annotations.json';st.publish=publish
    st.main()
    publish('three_way_scoring')
    compare_three()
    assert all(st.sha(p)==h for p,h in protected.items())
    import export_speaker_turns as exporter
    exporter.OUT=OUT;exporter.export()
    result=json.loads((OUT/'summary.json').read_text())
    publish('complete',result['new_segments'],result['new_segments'],summary=result)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        publish('failed',error=f'{type(exc).__name__}: {exc}');traceback.print_exc();raise
