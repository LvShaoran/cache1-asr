"""Independent speaker tracks for the authorized first AISHELL-4 meeting."""
import collections
import fcntl
import importlib.metadata
import io
import json
import os
from pathlib import Path
import re
import traceback

from resegment import (ROOT, BASE, RID, DIAG, norm, chars, metric, align, np, sf,
                       requests, sha, save, freeze, now, jieba, scoring_normalization_protocol)
from run import union, intersect_duration, speaker_mapping

OUT=ROOT/'evidence/capacity/aishell4_speaker_turns'
AUDIO=ROOT/'datasets/aishell4/speaker_turns'/RID


def merge_gaps(spans,gap):
    out=[]
    for a,b in sorted(spans):
        if out and a-out[-1][1]<=gap:
            out[-1][1]=max(out[-1][1],b)
        else:out.append([a,b])
    return out


def make_segments(wave,ann,vad,sr=16000):
    """Other speakers never influence a track's merge/cut decisions."""
    tracks=collections.defaultdict(list)
    for s in ann['diarization']['segments']:
        tracks[s['speaker']].append([max(0,round(s['start']*sr)),min(len(wave),round(s['end']*sr))])
    gaps=[(a[1],b[0]) for a,b in zip(vad,vad[1:]) if b[0]-a[1]>=.35]
    pauses=[round((a+b)*sr/2) for a,b in gaps]
    output=[]
    for speaker,spans in sorted(tracks.items()):
        turns=merge_gaps(spans,round(.3*sr))
        for ti,(a,b) in enumerate(turns):
            # 150 ms outer context, bounded by same-track gap midpoints.
            left=max(0,a-round(.15*sr), (turns[ti-1][1]+a)//2 if ti else 0)
            right=min(len(wave),b+round(.15*sr),(b+turns[ti+1][0])//2 if ti+1<len(turns) else len(wave))
            cuts=[left];reasons=['speaker_turn_start_with_context']
            while right-cuts[-1]>25*sr:
                start=cuts[-1]
                options=[p for p in pauses if start+5*sr<=p<=start+25*sr]
                if options:
                    cut=options[-1];reason='long_turn_vad_pause'
                else:
                    candidates=range(start+20*sr,start+25*sr+1,round(.04*sr))
                    cut=min(candidates,key=lambda p:float(np.mean(wave[max(left,p-640):min(right,p+640)]**2)))
                    reason='long_turn_low_energy_fallback_possible_word_cut'
                cuts.append(cut);reasons.append(reason)
            cuts.append(right)
            for i,(x,y) in enumerate(zip(cuts,cuts[1:])):
                if y<=x:continue
                output.append({'segment_id':f'{RID}_{speaker}_turn{ti:04d}_part{i:02d}',
                    'predicted_speaker':speaker,'turn_index':ti,'start_sample':x,'end_sample':y,
                    'start_seconds':x/sr,'end_seconds':y/sr,'duration_seconds':(y-x)/sr,
                    'turn_start_sample':a,'turn_end_sample':b,'boundary_reason':reasons[i],
                    'predicted_overlap_seconds':intersect_duration(ann['predicted_overlap_intervals'],x/sr,y/sr),
                    'sed_labels':sorted({e['label'] for e in ann['sed_events'] if e['start_seconds']<y/sr and e['end_seconds']>x/sr})})
    return sorted(output,key=lambda s:(s['predicted_speaker'],s['start_sample']))


def project_reference(segments,rows,mapping):
    """Only diagnostic alignment reference; all original text remains in final scoring."""
    track=collections.defaultdict(list)
    for s in segments:
        s['diagnostic_source_speaker']=mapping.get(s['predicted_speaker'])
        s['projected_reference_parts']=[]
        track[s['diagnostic_source_speaker']].append(s)
    missing=[];assigned=0
    for r in rows:
        items=r.get('reference_alignment') or []
        assert chars(r['reference_lexical'])==chars(''.join(x['text'] for x in items))
        for i,item in enumerate(items):
            t=r['start_sample']+round((item['start_seconds']+item['end_seconds'])*8000)
            candidates=[s for s in track[r['speaker_id']] if s['start_sample']<=t<s['end_sample']]
            assert len(candidates)<=1,'Same-speaker audio duplicated'
            value={'source_id':r['sample_id'],'item_index':i,'text':item['text'],'midpoint_sample':t}
            if candidates:candidates[0]['projected_reference_parts'].append(value);assigned+=1
            else:missing.append(value)
    for s in segments:
        s['reference_for_alignment']=' '.join(p['text'] for p in s['projected_reference_parts'])
    return {'assigned_items':assigned,'uncovered_items':missing,
            'note':'Uncovered items are NOT deleted from scoring reference; projection only for forced alignment.'}


def components(old,new):
    """Common temporal components on ONE speaker track, including unmatched clips."""
    items=[(r['start_sample'],r['end_sample'],'old',r) for r in old]
    items += [(r['start_sample'],r['end_sample'],'new',r) for r in new]
    groups=[]
    for a,b,kind,row in sorted(items,key=lambda x:(x[0],x[1],x[2])):
        if not groups or a>groups[-1]['end_sample']:
            groups.append({'start_sample':a,'end_sample':b,'old':[],'new':[]})
        g=groups[-1];g['end_sample']=max(g['end_sample'],b);g[kind].append(row)
    for g in groups:
        g['old'].sort(key=lambda r:(r['start_sample'],r['sample_id']))
        g['new'].sort(key=lambda r:(r['start_sample'],r['segment_id']))
    return groups


def evaluate(rows,outputs,mapping):
    totals=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(collections.Counter))))
    blocks=[];seen_old=[];seen_new=[]
    official={r['speaker_id'] for r in rows}
    tracks=official|{mapping.get(r['predicted_speaker'],'unmapped:'+r['predicted_speaker']) for r in outputs}
    for speaker in sorted(tracks):
        old=[r for r in rows if r['speaker_id']==speaker]
        new=[r for r in outputs if mapping.get(r['predicted_speaker'],'unmapped:'+r['predicted_speaker'])==speaker]
        for g in components(old,new):
            reference=' '.join(r['reference_lexical'] for r in g['old'])
            oldhyp=' '.join(r['transcript'] for r in g['old']);newhyp=' '.join(r['transcript'] for r in g['new'])
            scores={stage:{'old':metric(reference,oldhyp,rules),'new':metric(reference,newhyp,rules)} for stage,rules in [('baseline',False),('rules',True)]}
            overlap=any(r['other_speaker_overlap_seconds']>0 for r in g['old'])
            group='source_overlap' if overlap else 'source_nonoverlap' if g['old'] else 'no_source_reference'
            for key in ['all','speaker/'+speaker,group]:
                for stage,versions in scores.items():
                    for version,metrics in versions.items():
                        for m,v in metrics.items():totals[key][stage][version][m].update(errors=v['errors'],reference_units=v['reference_units'],blocks=1)
            oldids=[r['sample_id'] for r in g['old']];newids=[r['segment_id'] for r in g['new']]
            seen_old+=oldids;seen_new+=newids
            blocks.append({'block_id':len(blocks),'speaker':speaker,'start_seconds':g['start_sample']/16000,
                'end_seconds':g['end_sample']/16000,'group':group,'old_sample_ids':oldids,'new_segment_ids':newids,
                'reference_lexical':reference,'old_transcript':oldhyp,'new_transcript':newhyp,'scores':scores})
    assert sorted(seen_old)==sorted(r['sample_id'] for r in rows)
    assert sorted(seen_new)==sorted(r['segment_id'] for r in outputs)
    for groups in totals.values():
        for versions in groups.values():
            for metrics in versions.values():
                for v in metrics.values():v['rate']=v['errors']/v['reference_units'] if v['reference_units'] else None
            for m in ['cer','wer']:assert versions['old'][m]['reference_units']==versions['new'][m]['reference_units']
    with (OUT/'comparison.jsonl').open('w') as f:
        for b in blocks:f.write(json.dumps(b,ensure_ascii=False,allow_nan=False)+'\n')
    return {'updated_at':now(),'status':'complete','recording_id':RID,'original_rows':len(rows),'new_segments':len(outputs),
        'blocks':len(blocks),'paired_metrics':totals,'speaker_mapping':mapping,
        'alignment_reference_status':dict(collections.Counter(r['reference_alignment']['status'] for r in outputs)),
        'alignment_asr_status':dict(collections.Counter(r['asr_alignment']['status'] for r in outputs)),
        'short_segments_under_1s':sum(r['duration_seconds']<1 for r in outputs),
        'empty_asr':sum(not r['transcript'] for r in outputs),
        'boundary_reasons':dict(collections.Counter(r['boundary_reason'] for r in outputs)),
        'limitations':['Per-speaker temporal-component paired diagnostic, not prior global 71-block metric or official cpWER.',
            'Mapping fixed by temporal overlap before ASR, not optimized by transcript error.',
            'Mixed audio can yield other-speaker words inside a target track; counted, not silently deduplicated.',
            'All original references retained including missing predicted coverage; unmatched predicted outputs counted as insertions.'],
        'new_qualified_hours':0}


def publish(stage,done=0,total=0,error=None,summary=None):
    save(OUT/'status.json',{'updated_at':now(),'stage':stage,'processed_segments':done,'total_segments':total,
                          'recording_id':RID,'pid':os.getpid(),'error':error})
    begin,end='<!-- aishell4-speaker-turns -->','<!-- /aishell4-speaker-turns -->'
    block=f'''{begin}
## AISHELL-4 第一场按说话人连续发言切分

更新时间：{now()}；会话 `{RID}`；状态 `{stage}`，{done}/{total} 新片段。
每个说话人独立合并 ≤0.3 秒断裂，其他人加入/退出不切断其发言。每个连续发言段加至多 0.15 秒外侧上下文，同轨不重复；超过 25 秒才优先在 VAD 停顿处切，无法找到时低能量兜底并标记。
SED 与重叠仅作标注；短暂预测不删除，不用参考文字决定切点。新片段重新 ASR 和双路对齐，允许不同说话人音频范围重叠。
评价先用固定时间交集映射对应官方说话人，再按说话人独立组成新旧共同时间块。全部 355 条原参考计入一次；预测遗漏按缺失保留，额外片段按插入计入。**不把不同说话人输出拼成一条重复文本；也不把本轮分数与上一轮全局 71 块分数直接混比。**
仅第一场；原始 TextGrid、人审与前两轮证据保留，未做语音分离、不新增合格小时。

[状态](../evidence/capacity/aishell4_speaker_turns/status.json) · [统计](../evidence/capacity/aishell4_speaker_turns/summary.json) · [新旧对照](../evidence/capacity/aishell4_speaker_turns/comparison.jsonl) · [新片段](../evidence/capacity/aishell4_speaker_turns/rows/) · [日志](../evidence/capacity/aishell4_speaker_turns/processing.log)
'''
    if summary:
        block+='\n| 相同说话人/时间块/参考 | 原官方切片 CER | 新预测切片 CER | 原 WER | 新 WER |\n|---|---:|---:|---:|---:|\n'
        for key,label in [('baseline','字面规则'),('rules','当前数字/字形规则')]:
            v=summary['paired_metrics']['all'][key]
            block+=f"| {label} | {v['old']['cer']['rate']:.4%} | {v['new']['cer']['rate']:.4%} | {v['old']['wer']['rate']:.4%} | {v['new']['wer']['rate']:.4%} |\n"
    if error:block+='\n错误：'+error+'\n'
    block+=end
    p=ROOT/'data_registry/CAPACITY.md'
    with (BASE.parent/'processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);text=p.read_text()
        if begin in text:text=text[:text.index(begin)]+block+text[text.index(end)+len(end):]
        else:
            index=text.index('<!-- aishell4-resegmentation -->');text=text[:index]+block+'\n\n'+text[index:]
        text=re.sub(r'^最后修改：.*$',f'最后修改：{now()}（北京时间）。',text,count=1,flags=re.M)
        lines=text.splitlines()
        for i,line in enumerate(lines):
            if line.startswith('| zh07 |'):
                cols=line.split('|');cols[4]=cols[4].split(' 第一场按人连续切分：')[0].rstrip()+f' 第一场按人连续切分：{stage}（{done}/{total}），见最新对照章节。 '
                lines[i]='|'.join(cols);break
        tmp=p.with_suffix('.md.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(p)


def main():
    OUT.mkdir(parents=True,exist_ok=True);AUDIO.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    done=total=0
    try:
        publish('preflight')
        rp=BASE/'recordings/aishell4'/f'{RID}.json';rec=json.loads(rp.read_text());ann=json.loads(DIAG.read_text())
        paths=sorted((BASE/'rows/aishell4').glob(RID+'*.json'))
        rows=sorted([json.loads(p.read_text()) for p in paths],key=lambda r:(r['start_sample'],r['sample_id']))
        assert len(rows)==355 and all(r['collection_role']=='development' and not r['redacted'] for r in rows)
        protected=paths+[rp,DIAG,Path(rec['normalized_audio_path']),BASE/'protocol.json',BASE/'partition.json',ROOT/'data_registry/ASR_REVIEW.html']
        protected+=list((ROOT/'data_registry/aishell4/pilot_20261030').glob('*review*.json*'))
        protected+=list((ROOT/'evidence/capacity/aishell4_resegmentation').glob('*.json*'))
        hashes={str(p):sha(p) for p in protected};freeze(OUT/'input_hashes.json',hashes)
        assert sha(rec['normalized_audio_path'])==rec['normalized_audio_sha256']==ann['normalized_audio_sha256']
        wave,sr=sf.read(rec['normalized_audio_path'],dtype='float32');assert sr==16000 and wave.ndim==1
        segments=make_segments(wave,ann,rec['vad_intervals_seconds']);total=len(segments)
        mapping_info=speaker_mapping(ann['diarization']['segments'],rows);mapping=mapping_info['mapping']
        freeze(OUT/'speaker_mapping.json',mapping_info)
        projection=project_reference(segments,rows,mapping);freeze(OUT/'reference_projection.json',projection)
        freeze(OUT/'segments.json',segments)
        session=requests.Session();session.trust_env=False
        r=session.get('http://127.0.0.1:8002/v1/models',timeout=30);r.raise_for_status();model=r.json()['data'][0]['id']
        r=session.get('http://127.0.0.1:8010/health',timeout=30);r.raise_for_status();health=r.json()
        helpers=[Path(__file__),Path(__file__).with_name('run.py'),Path(__file__).with_name('resegment.py'),
                 ROOT/'DataFlow/dataflow/utils/speech/error_rates.py',ROOT/'DataFlow/dataflow/utils/speech/glyphs.py']
        freeze(OUT/'protocol.json',{'recording_id':RID,'code_sha256':{str(p):sha(p) for p in helpers},
            'input_hashes_sha256':sha(OUT/'input_hashes.json'),'segmentation_sha256':sha(OUT/'segments.json'),
            'gap_merge_seconds':.3,'outer_context_seconds':.15,'max_segment_seconds':25,'vad_gap_seconds':.35,
            'speaker_mapping_sha256':sha(OUT/'speaker_mapping.json'),'asr_model':model,'asr_language':'zh','asr_prompt':'',
            'aligner':health,'scoring':scoring_normalization_protocol(),
            'jieba_version':importlib.metadata.version('jieba'),'jieba_HMM':False,
            'jieba_dictionary_sha256':sha(Path(jieba.__file__).parent/'dict.txt'),
            'metric':'per speaker temporal-component paired CER and jieba WER; fixed temporal mapping; all reference rows retained',
            'no_text_optimized_mapping':True,'other_meetings_processed':False})
        outputs=[]
        with sf.SoundFile(rec['normalized_audio_path']) as source:
            for s in segments:
                dest=OUT/'rows'/f'{s["segment_id"]}.json'
                if dest.exists():outputs.append(json.loads(dest.read_text()));done+=1;continue
                publish('ASR_and_dual_alignment',done,total)
                ap=AUDIO/f'{s["segment_id"]}.wav'
                source.seek(s['start_sample']);pcm=source.read(s['end_sample']-s['start_sample'],dtype='int16')
                if not ap.exists():sf.write(ap,pcm,16000,subtype='PCM_16')
                actual,rate=sf.read(ap,dtype='int16');assert rate==16000 and np.array_equal(pcm,actual)
                audio=ap.read_bytes();responses=OUT/'responses'/s['segment_id'];ar=responses/'asr.json'
                if ar.exists():body=json.loads(ar.read_text())
                else:
                    with io.BytesIO(audio) as f:
                        r=session.post('http://127.0.0.1:8002/v1/audio/transcriptions',files={'file':('audio.wav',f,'audio/wav')},
                            data={'model':model,'response_format':'json','language':'zh'},timeout=(10,180))
                    r.raise_for_status();body=r.json();save(ar,body)
                if not isinstance(body.get('text'),str):raise ValueError('ASR response missing text')
                text=re.sub(r'^\s*(?:language\s+[^<\r\n]+)?<asr_text>','',body['text'],count=1).strip()
                ra=align(session,audio,s['reference_for_alignment'],responses/'reference_alignment.json',s['duration_seconds'])
                aa=align(session,audio,text,responses/'asr_alignment.json',s['duration_seconds'])
                result=dict(s,transcript=text,audio_path=str(ap),audio_sha256=sha(ap),reference_alignment=ra,asr_alignment=aa)
                save(dest,result);outputs.append(result);done+=1;print(now(),done,total,s['segment_id'],flush=True)
        publish('scoring',done,total)
        summary=evaluate(rows,outputs,mapping)
        assert all(sha(p)==h for p,h in hashes.items()),'Protected evidence changed'
        summary['reference_projection_uncovered_items']=len(projection['uncovered_items'])
        summary['audio_clip_seconds']=sum(r['duration_seconds'] for r in outputs)
        summary['unique_audio_seconds']=sum(b-a for a,b in union([(r['start_seconds'],r['end_seconds']) for r in outputs]))
        summary['protected_files_unchanged']=len(hashes)
        save(OUT/'summary.json',summary)
        save(OUT/'validation.json',{'updated_at':now(),'all_355_source_rows_scored_once':True,'all_new_segments_scored_once':True,
            'paired_denominators_equal':True,'new_audio_pcm_matches_original':True,'protected_files_unchanged':len(hashes),
            'per_speaker_no_audio_duplicates':True})
        publish('complete',done,total,summary=summary)
    except Exception as exc:
        publish('failed',done,total,error=f'{type(exc).__name__}: {exc}');traceback.print_exc();raise


if __name__=='__main__':main()
