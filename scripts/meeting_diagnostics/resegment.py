"""One-meeting, reference-blind resegmentation experiment; fixed paired evaluation blocks."""
import base64
import bisect
import collections
import fcntl
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import traceback

sys.path.insert(0, '/data/lsr/local_services')
from runtime_env import environment
os.environ.update(environment())
sys.path.insert(0, '/data/lsr/dataflow/DataFlow')
from dataflow.utils.speech.error_rates import normalize_text, character_tokens, edit_distance, scoring_normalization_protocol
import jieba
import numpy as np
import requests
import soundfile as sf
from run import ROOT, BASE, sha, save, freeze, now, union, intersect_duration

RID = '20200616_M_R001S01C01'
OUT = ROOT / 'evidence/capacity/aishell4_resegmentation'
AUDIO = ROOT / 'datasets/aishell4/resegmentation' / RID
DIAG = ROOT / 'evidence/capacity/aishell4_diagnostics/recordings' / RID / 'annotations.json'
TOKENIZER = jieba.Tokenizer()
TOKENIZER.tmp_dir = '/data/lsr/.cache'
TOKENIZER.cache_file = 'jieba_aishell1.cache'


def norm(text, rules=False):
    return normalize_text(text, language='zh', normalize_numbers=rules, normalize_glyphs=rules)


def chars(text):
    return ''.join(character_tokens(norm(text)))


def boundaries(wave, vad, ann, sr=16000):
    """Audio-only boundaries. Retain the entire waveform exactly once."""
    duration=len(wave)/sr
    gaps=[(a[1], b[0]) for a,b in zip(vad,vad[1:]) if b[0]-a[1]>=.35]
    candidates=collections.defaultdict(set)
    for a,b in gaps:
        candidates[round((a+b)*sr/2)].add('vad_pause')
    # Active speaker sets, with >= 0.6 s persistence to avoid tiny turn chatter.
    edges=collections.defaultdict(list)
    for s in ann['diarization']['segments']:
        edges[s['start']].append((s['speaker'],1))
        edges[s['end']].append((s['speaker'],-1))
    active=collections.Counter(); states=[];times=sorted(edges)
    for i,t in enumerate(times[:-1]):
        for speaker,delta in edges[t]:active[speaker]+=delta
        state=tuple(sorted(k for k,v in active.items() if v>0))
        end=times[i+1]
        if states and states[-1][2]==state:states[-1]=(states[-1][0],end,state)
        else:states.append((t,end,state))
    previous=None
    for a,b,state in states:
        if state and b-a>=.6:
            if previous is not None and state!=previous:
                candidates[round(a*sr)].add('speaker_or_overlap_change')
            previous=state
    # Only explicit non-speech labels supply extra cut proposals. No audio removed.
    for e in ann['sed_events']:
        if e['label'] not in {'Breathing','Laughter','Mechanisms'} or e['end_seconds']-e['start_seconds']<.5:continue
        for t in (e['start_seconds'],e['end_seconds']):
            candidates[round(t*sr)].add('sed_event_boundary')
    # Prefer nearby silence over cutting at an exact model transition.
    snapped=collections.defaultdict(set)
    mids=[round((a+b)*sr/2) for a,b in gaps]
    for c,reasons in candidates.items():
        close=min(mids,key=lambda m:abs(m-c)) if mids else c
        if abs(close-c)<=.25*sr:c=close
        if 0<c<len(wave):snapped[c].update(reasons)
    ordered=sorted(snapped)
    cuts=[0];why={0:['recording_start']}
    while len(wave)-cuts[-1]>25*sr:
        start=cuts[-1]
        options=[c for c in ordered if start+3*sr<=c<=start+25*sr]
        if options:
            cut=options[0];reason=sorted(snapped[cut])
        else:
            # No stable pause/turn: choose the lowest-energy 80 ms window within 20–25 s.
            opts=range(start+20*sr,min(len(wave),start+25*sr)+1,int(.04*sr))
            cut=min(opts,key=lambda c:float(np.mean(wave[max(0,c-640):min(len(wave),c+640)]**2)))
            reason=['length_limit_low_energy_not_guaranteed_word_boundary']
        cuts.append(cut);why[cut]=reason
    # Apply remaining meaningful boundaries, but avoid a final fragment shorter than 1 s.
    for c in ordered:
        if cuts[-1]+3*sr<=c<=len(wave)-sr:
            cuts.append(c);why[c]=sorted(snapped[c])
    cuts.append(len(wave));why[len(wave)]=['recording_end']
    return cuts,why


def common_blocks(cuts, rows):
    """Evaluation only: merge new clips until no original reference/ASR clip is split."""
    safe=[0]
    for c in cuts[1:-1]:
        if not any(r['start_sample']<c<r['end_sample'] for r in rows):safe.append(c)
    safe.append(cuts[-1])
    return list(zip(safe,safe[1:]))


def reference_parts(cuts, rows):
    """Timestamp projection is only for alignment diagnostics, never scoring truth."""
    parts=collections.defaultdict(list)
    for r in rows:
        items=r.get('reference_alignment') or []
        if chars(r['reference_lexical'])!=chars(''.join(x['text'] for x in items)):
            raise ValueError('Reference alignment text mismatch: '+r['sample_id'])
        for j,item in enumerate(items):
            t=r['start_sample']+round((item['start_seconds']+item['end_seconds'])*8000)
            t=max(0,min(cuts[-1]-1,t))
            index=bisect.bisect_right(cuts,t)-1
            parts[index].append({'source_id':r['sample_id'],'speaker_id':r['speaker_id'],
                                'source_start_sample':r['start_sample'],'item_index':j,
                                'projected_midpoint_sample':t,'text':item['text']})
    for values in parts.values():
        values.sort(key=lambda p:(p['source_start_sample'],p['source_id'],p['item_index']))
    return parts


def metric(reference,hypothesis,rules):
    ref,hyp=norm(reference,rules),norm(hypothesis,rules)
    result={}
    for name,a,b in [('cer',character_tokens(ref),character_tokens(hyp)),
                     ('wer',list(TOKENIZER.cut(''.join(ref.split()),HMM=False)),list(TOKENIZER.cut(''.join(hyp.split()),HMM=False)))]:
        n=edit_distance(a,b)
        result[name]={'errors':n,'reference_units':len(a),'rate':n/len(a) if a else None}
    return result


def publish(stage,done=0,total=0,error=None,summary=None):
    state={'updated_at':now(),'recording_id':RID,'stage':stage,'processed_segments':done,'total_segments':total,
           'pid':os.getpid(),'error':error,'scope':'one development meeting; remaining 10 not run'}
    save(OUT/'status.json',state)
    start,end='<!-- aishell4-resegmentation -->','<!-- /aishell4-resegmentation -->'
    body=f'''{start}
## AISHELL-4 第一场重新切分对照

更新时间：{now()}；会话 `{RID}`；状态 `{stage}`，新片段 {done}/{total}。
复用整场 normalization、VAD/信号诊断及已完成的 SED/pyannote；根据停顿、稳定说话人/重叠变化、非语音事件边界及长度限制重新切片。
保留整场音频一次、无删除无重叠复制；新片段重新 ASR、参考与 ASR 双路对齐。边界不使用参考文字或旧 ASR；强制长度切点仍可能截词。
对照以相同的共同时间块、完整来源参考和相同计分规则比较新旧转写；WER 使用固定 jieba 0.42.1/HMM=False，旧空格 WER 不参与比较。
参考对齐使用旧时间戳派生片段参考，仅用于诊断；正式计分使用完整原参考句，不用其时间戳拆字结果作真值。
重叠仍为混合人声，来源各说话人按原句起点串行排列，仅作本次单流诊断；不是正式多人转写评测。联合流程试验不能单独归因 SED/VAD/diarization 效果。
没有语音分离、语义豁免或参考改写；未处理其余会议、封存集，不新增合格小时。

[状态](../evidence/capacity/aishell4_resegmentation/status.json) · [对照统计](../evidence/capacity/aishell4_resegmentation/summary.json) · [共同时间块与新旧文本](../evidence/capacity/aishell4_resegmentation/comparison.jsonl) · [新片段与双路对齐](../evidence/capacity/aishell4_resegmentation/rows/) · [日志](../evidence/capacity/aishell4_resegmentation/processing.log)
'''
    if summary:
        body+='\n| 同块同参考口径 | 原切片 CER | 新切片 CER | 原切片 WER | 新切片 WER |\n|---|---:|---:|---:|---:|\n'
        for name,label in [('baseline','字面规则'),('rules','当前数字/字形规则')]:
            s=summary['paired_metrics']['all'][name]
            body+=f"| {label} | {s['old']['cer']['rate']:.4%} | {s['new']['cer']['rate']:.4%} | {s['old']['wer']['rate']:.4%} | {s['new']['wer']['rate']:.4%} |\n"
        body+=f"\n原独立短句历史 CER 为 {summary['historical_clip_cer']:.4%}，与共同块口径不能直接混比。共同块 {summary['blocks']} 个；原参考 {summary['original_rows']} 条全部覆盖。\n"
    if error:body+='\n错误：`'+error+'`。\n'
    body+=end
    path=ROOT/'data_registry/CAPACITY.md'
    with (BASE.parent/'processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        text=path.read_text()
        if start in text:text=text[:text.index(start)]+body+text[text.index(end)+len(end):]
        else:
            pos=text.index('<!-- aishell4-diagnostics -->');text=text[:pos]+body+'\n\n'+text[pos:]
        text=re.sub(r'^最后修改：.*$',f'最后修改：{now()}（北京时间）。',text,count=1,flags=re.M)
        lines=text.splitlines()
        for i,line in enumerate(lines):
            if line.startswith('| zh07 |'):
                cols=line.split('|');cols[4]=cols[4].split(' 第一场重新切分：')[0].rstrip()+f' 第一场重新切分：{stage}（{done}/{total}），详见对照章节。 '
                lines[i]='|'.join(cols);break
        tmp=path.with_suffix('.md.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(path)


def align(session,audio,text,dest,duration):
    if not text.strip():return {'status':'empty_text','items':[]}
    if dest.exists():body=json.loads(dest.read_text())
    else:
        r=session.post('http://127.0.0.1:8010/v1/align',json={'audio':'data:audio/wav;base64,'+base64.b64encode(audio).decode(),
                      'text':text,'language':'Chinese'},timeout=(10,180))
        r.raise_for_status();body=r.json();save(dest,body)
    if not isinstance(body.get('items'),list):raise ValueError('Invalid alignment response')
    valid=bool(body['items'])
    last=-1
    for x in body['items']:
        a,b=x['start_time'],x['end_time']
        valid=valid and math.isfinite(a) and math.isfinite(b) and 0<=a<=b<=duration+.08 and a>=last
        last=a
    return {'status':'valid' if valid else 'invalid_timing','items':body['items']}


def evaluate(rows,newrows,cuts):
    blocks=common_blocks(cuts,rows)
    results=[];seen_old=[];seen_new=[]
    totals=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(collections.Counter))))
    for index,(a,b) in enumerate(blocks):
        old=[r for r in rows if a<=r['start_sample'] and r['end_sample']<=b]
        new=[r for r in newrows if a<=r['start_sample'] and r['end_sample']<=b]
        seen_old += [r['sample_id'] for r in old];seen_new += [r['segment_id'] for r in new]
        ref=' '.join(r['reference_lexical'] for r in old)
        prev=' '.join(r['transcript'] for r in old);curr=' '.join(r['transcript'] for r in new)
        overlap=any(r['other_speaker_overlap_seconds']>0 for r in old)
        score={name:{'old':metric(ref,prev,rules),'new':metric(ref,curr,rules)} for name,rules in [('baseline',False),('rules',True)]}
        for group in ['all','source_overlap' if overlap else 'source_nonoverlap']:
            for name,versions in score.items():
                for version,metrics in versions.items():
                    for m,v in metrics.items():totals[group][name][version][m].update(errors=v['errors'],reference_units=v['reference_units'],blocks=1)
        results.append({'block_id':index,'start_seconds':a/16000,'end_seconds':b/16000,
                        'source_overlap':overlap,'old_sample_ids':[r['sample_id'] for r in old],
                        'new_segment_ids':[r['segment_id'] for r in new],
                        'reference_lexical':ref,'old_transcript':prev,'new_transcript':curr,'scores':score})
    assert sorted(seen_old)==sorted(r['sample_id'] for r in rows)
    assert sorted(seen_new)==sorted(r['segment_id'] for r in newrows)
    for groups in totals.values():
        for versions in groups.values():
            for metrics in versions.values():
                for v in metrics.values():v['rate']=v['errors']/v['reference_units'] if v['reference_units'] else None
            for m in ('cer','wer'):assert versions['old'][m]['reference_units']==versions['new'][m]['reference_units']
    with (OUT/'comparison.jsonl').open('w') as f:
        for r in results:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    return {'updated_at':now(),'recording_id':RID,'status':'complete','blocks':len(blocks),
            'original_rows':len(rows),'new_segments':len(newrows),'paired_metrics':totals,
            'historical_clip_cer':sum(r['source_scores']['character_errors'] for r in rows)/sum(r['source_scores']['reference_characters'] for r in rows),
            'reference_alignment_status':dict(collections.Counter(r['reference_alignment']['status'] for r in newrows)),
            'asr_alignment_status':dict(collections.Counter(r['asr_alignment']['status'] for r in newrows)),
            'boundary_reasons':dict(collections.Counter(x for r in newrows for x in r['start_reasons'])),
            'empty_asr_segments':sum(not r['transcript'] for r in newrows),
            'comparison_limitations':['Common blocks change scoring from historical per-clip scoring; compare paired columns only.',
                'Overlapping references serialized in source-start order; not cpWER or speaker-attributed CER.',
                'New ASR covers whole meeting once; old clips may duplicate overlap audio and omit unannotated gaps.',
                'This tests the combined segmentation pipeline, not individual module causality.',
                'Reference timestamp projection is diagnostic only, may be inaccurate in overlap.'],
            'asr_new_requests_expected':len(newrows),'new_qualified_hours':0}


def main():
    OUT.mkdir(parents=True,exist_ok=True);AUDIO.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    done=0;total=0
    try:
        publish('preflight')
        record_path=BASE/'recordings/aishell4'/f'{RID}.json'
        rec=json.loads(record_path.read_text());ann=json.loads(DIAG.read_text())
        paths=sorted((BASE/'rows/aishell4').glob(RID+'*.json'))
        rows=sorted([json.loads(p.read_text()) for p in paths],key=lambda r:(r['start_sample'],r['sample_id']))
        assert len(rows)==355 and all(r['collection_role']=='development' and not r['redacted'] for r in rows)
        wave,sr=sf.read(rec['normalized_audio_path'],dtype='float32');assert sr==16000 and wave.ndim==1
        assert sha(rec['normalized_audio_path'])==rec['normalized_audio_sha256']
        assert ann['normalized_audio_sha256']==rec['normalized_audio_sha256']
        protected=paths+[record_path,DIAG,Path(rec['normalized_audio_path']),BASE/'protocol.json',BASE/'partition.json',
                        ROOT/'data_registry/ASR_REVIEW.html']
        protected+=list((ROOT/'data_registry/aishell4/pilot_20261030').glob('*review*.json*'))
        hashes={str(p):sha(p) for p in protected};freeze(OUT/'input_hashes.json',hashes)
        cuts,reasons=boundaries(wave,rec['vad_intervals_seconds'],ann)
        parts=reference_parts(cuts,rows)
        total=len(cuts)-1
        segments=[]
        for i,(a,b) in enumerate(zip(cuts,cuts[1:])):
            segments.append({'segment_id':f'{RID}_{i:04d}','start_sample':a,'end_sample':b,
                'start_seconds':a/sr,'end_seconds':b/sr,'duration_seconds':(b-a)/sr,'start_reasons':reasons[a],
                'projected_reference_parts':parts[i], 'reference_for_alignment':' '.join(p['text'] for p in parts[i]),
                'predicted_overlap_seconds':intersect_duration(ann['predicted_overlap_intervals'],a/sr,b/sr),
                'sed_labels':sorted({e['label'] for e in ann['sed_events'] if e['start_seconds']<b/sr and e['end_seconds']>a/sr})})
        assert cuts[0]==0 and cuts[-1]==len(wave) and all(0<b-a<=25*sr for a,b in zip(cuts,cuts[1:]))
        freeze(OUT/'segments.json',segments)
        session=requests.Session();session.trust_env=False
        r=session.get('http://127.0.0.1:8002/v1/models',timeout=30);r.raise_for_status();model=r.json()['data'][0]['id']
        r=session.get('http://127.0.0.1:8010/health',timeout=30);r.raise_for_status();align_health=r.json()
        protocol={'recording_id':RID,'code_sha256':sha(__file__),'input_hashes_sha256':sha(OUT/'input_hashes.json'),
                  'segments_sha256':sha(OUT/'segments.json'),'asr_model':model,'asr_language':'zh','asr_prompt':'',
                  'aligner':align_health,'scoring':scoring_normalization_protocol(),
                  'scoring_code_sha256':sha(ROOT/'DataFlow/dataflow/utils/speech/error_rates.py'),
                  'glyph_code_sha256':sha(ROOT/'DataFlow/dataflow/utils/speech/glyphs.py'),
                  'tokenizer':{'version':importlib.metadata.version('jieba'),'HMM':False,'dictionary_sha256':sha(Path(jieba.__file__).parent/'dict.txt')},
                  'segmentation':'audio only; full timeline tiled once; min 3s proposals, max 25s; see frozen source',
                  'reference':'whole original lexical sentences for score; aligned token midpoints for diagnostic alignment only',
                  'comparison':'common blocks that cut neither original nor new clips; fixed reference, fixed order, identical denominators',
                  'semantic_exemptions':False,'holdout_processed':False}
        freeze(OUT/'protocol.json',protocol)
        outputs=[]
        with sf.SoundFile(rec['normalized_audio_path']) as source:
            for i,s in enumerate(segments):
                path=OUT/'rows'/f'{s["segment_id"]}.json'
                if path.exists():outputs.append(json.loads(path.read_text()));done+=1;continue
                publish('ASR_and_dual_alignment',done,total)
                ap=AUDIO/f'{s["segment_id"]}.wav'
                if not ap.exists():
                    source.seek(s['start_sample']);pcm=source.read(s['end_sample']-s['start_sample'],dtype='int16')
                    sf.write(ap,pcm,sr,subtype='PCM_16')
                assert sf.info(ap).frames==s['end_sample']-s['start_sample']
                audio=ap.read_bytes();responses=OUT/'responses'/s['segment_id']
                response_path=responses/'asr.json'
                if response_path.exists():body=json.loads(response_path.read_text())
                else:
                    with io.BytesIO(audio) as stream:
                        r=session.post('http://127.0.0.1:8002/v1/audio/transcriptions',
                            files={'file':('audio.wav',stream,'audio/wav')},data={'model':model,'response_format':'json','language':'zh'},timeout=(10,180))
                    r.raise_for_status();body=r.json();save(response_path,body)
                if not isinstance(body.get('text'),str):raise ValueError('ASR text missing')
                transcript=re.sub(r'^\s*(?:language\s+[^<\r\n]+)?<asr_text>','',body['text'],count=1).strip()
                ra=align(session,audio,s['reference_for_alignment'],responses/'reference_alignment.json',s['duration_seconds'])
                aa=align(session,audio,transcript,responses/'asr_alignment.json',s['duration_seconds'])
                result=dict(s,transcript=transcript,audio_path=str(ap),audio_sha256=sha(ap),reference_alignment=ra,asr_alignment=aa)
                save(path,result);outputs.append(result);done+=1
                print(now(),done,total,s['segment_id'],flush=True)
        publish('scoring_common_blocks',done,total)
        summary=evaluate(rows,outputs,cuts)
        assert all(sha(p)==h for p,h in hashes.items()),'Protected inputs changed'
        summary['protected_files_unchanged']=len(hashes)
        summary['full_audio_coverage_seconds']=len(wave)/sr
        save(OUT/'summary.json',summary)
        save(OUT/'validation.json',{'updated_at':now(),'source_files_unchanged':len(hashes),'all_355_source_rows_scored_once':True,
             'audio_frames_partitioned_exactly_once':len(wave),'new_segments':total,'paired_denominators_identical':True,
             'new_asr_audio_differs_from_old':True,'formal_multi_speaker_metric':False})
        publish('complete',done,total,summary=summary)
    except Exception as exc:
        publish('failed',done,total,error=f'{type(exc).__name__}: {exc}');traceback.print_exc();raise


if __name__=='__main__':main()
