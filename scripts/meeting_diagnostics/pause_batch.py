"""Validate the frozen pause-cut policy on the other ten AISHELL-4 development meetings."""
import bisect
import collections
import fcntl
import html
from html.parser import HTMLParser
import io
import json
import os
from pathlib import Path
import re
import traceback

from pause_segmentation import RULES,pause_candidates,select_cuts,r

ROOT=r.ROOT
OUT=ROOT/'evidence/capacity/aishell4_pause_validation'
AUDIO=ROOT/'datasets/aishell4/pause_validation'
FIRST=r.RID


def projected_references(cuts,rows):
    parts=collections.defaultdict(list);unavailable=[];uncertain=set()
    for row in rows:
        items=row.get('reference_alignment') or []
        if r.chars(row['reference_lexical'])!=r.chars(''.join(x['text'] for x in items)):
            unavailable.append(row['sample_id'])
            uncertain.update(i for i,(a,b) in enumerate(zip(cuts,cuts[1:])) if a<row['end_sample'] and b>row['start_sample'])
            continue
        for i,item in enumerate(items):
            t=row['start_sample']+round((item['start_seconds']+item['end_seconds'])*8000)
            t=max(0,min(cuts[-1]-1,t));index=bisect.bisect_right(cuts,t)-1
            parts[index].append({'source_id':row['sample_id'],'source_start_sample':row['start_sample'],
                                'item_index':i,'text':item['text'],'midpoint_sample':t})
    for values in parts.values():values.sort(key=lambda p:(p['source_start_sample'],p['source_id'],p['item_index']))
    return parts,sorted(uncertain),unavailable


def evaluate(rows,outputs,cuts,dest):
    blocks=r.common_blocks(cuts,rows);result=[];seen_old=[];seen_new=[]
    totals=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(collections.Counter))))
    for i,(a,b) in enumerate(blocks):
        old=[x for x in rows if a<=x['start_sample'] and x['end_sample']<=b]
        new=[x for x in outputs if a<=x['start_sample'] and x['end_sample']<=b]
        oldids=[x['sample_id'] for x in old];newids=[x['segment_id'] for x in new]
        seen_old+=oldids;seen_new+=newids
        ref=' '.join(x['reference_lexical'] for x in old)
        hyps={'official':' '.join(x['transcript'] for x in old),'pause':' '.join(x['transcript'] for x in new)}
        scores={stage:{name:r.metric(ref,hyp,rules) for name,hyp in hyps.items()} for stage,rules in [('baseline',False),('rules',True)]}
        overlap=any(x['other_speaker_overlap_seconds']>0 for x in old)
        for group in ['all','source_overlap' if overlap else 'source_nonoverlap']:
            for stage,versions in scores.items():
                for name,metrics in versions.items():
                    for m,v in metrics.items():totals[group][stage][name][m].update(errors=v['errors'],reference_units=v['reference_units'],blocks=1)
        result.append({'block_id':i,'start_seconds':a/16000,'end_seconds':b/16000,'source_overlap':overlap,
                       'reference':ref,'hypotheses':hyps,'scores':scores,'old_sample_ids':oldids,'new_segment_ids':newids})
    assert collections.Counter(seen_old)==collections.Counter(x['sample_id'] for x in rows)
    assert collections.Counter(seen_new)==collections.Counter(x['segment_id'] for x in outputs)
    for stages in totals.values():
        for versions in stages.values():
            for metrics in versions.values():
                for v in metrics.values():v['rate']=v['errors']/v['reference_units'] if v['reference_units'] else None
            for m in ['cer','wer']:assert versions['official'][m]['reference_units']==versions['pause'][m]['reference_units']
    with (dest/'comparison.jsonl').open('w') as f:
        for b in result:f.write(json.dumps(b,ensure_ascii=False,allow_nan=False)+'\n')
    return result,totals


def export_review(dest,rec,blocks,outputs,summary):
    H=html.escape;byid={x['segment_id']:x for x in outputs}
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>AISHELL-4 停顿切分对照</title>',
          '<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 20px;line-height:1.6}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px}details{border:1px solid #ccc;padding:12px;margin:12px 0}</style>',
          f"<h1>{H(rec['recording_id'])}</h1><p>官方参考完整计入，原切片与新切片在共同时间块比较；不考核说话人归属。对齐缺失不删除参考，异常输出不自动修复。</p><table><tr><th>方案</th><th>CER</th><th>WER</th></tr>"]
    for name,label in [('official','原官方切片'),('pause','可靠停顿切分')]:
        v=summary['metrics']['all']['rules'][name]
        page.append(f"<tr><td>{label}</td><td>{v['cer']['rate']:.4%}（{v['cer']['errors']}/{v['cer']['reference_units']}）</td><td>{v['wer']['rate']:.4%}（{v['wer']['errors']}/{v['wer']['reference_units']}）</td></tr>")
    page.append('</table><p>按新增字符错误数降序排列。</p>')
    for b in sorted(blocks,key=lambda b:b['scores']['rules']['pause']['cer']['errors']-b['scores']['rules']['official']['cer']['errors'],reverse=True):
        url=os.path.relpath(rec['normalized_audio_path'],dest)+f"#t={b['start_seconds']},{b['end_seconds']}"
        page.append(f"<details><summary>块{b['block_id']} {b['start_seconds']:.2f}–{b['end_seconds']:.2f}s</summary><audio controls preload='none' src='{H(url,quote=True)}'></audio><table>")
        for label,text in [('参考',b['reference']),('旧转写',b['hypotheses']['official']),('新转写',b['hypotheses']['pause'])]:page.append(f'<tr><th>{label}</th><td>{H(text)}</td></tr>')
        page.append('</table>')
        for sid in b['new_segment_ids']:
            x=byid[sid];url=os.path.relpath(x['audio_path'],dest)
            page.append(f"<details><summary>新段{x['start_seconds']:.2f}–{x['end_seconds']:.2f}s</summary><audio controls preload='none' src='{H(url,quote=True)}'></audio><p>{H(x['transcript'])}</p><p>参考对齐：{H(x['reference_alignment']['status'])}</p></details>")
        page.append('</details>')
    page.append('</html>');(dest/'review.html').write_text('\n'.join(page))


def aggregate():
    meetings={p.parent.name:json.loads(p.read_text()) for p in sorted((OUT/'meetings').glob('*/summary.json'))}
    totals=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(collections.Counter)))
    for s in meetings.values():
        for stage,versions in s['metrics']['all'].items():
            for name,metrics in versions.items():
                for m,v in metrics.items():totals[stage][name][m].update(errors=v['errors'],reference_units=v['reference_units'],blocks=v['blocks'])
    for versions in totals.values():
        for metrics in versions.values():
            for v in metrics.values():v['rate']=v['errors']/v['reference_units'] if v['reference_units'] else None
    improved={m:sum(s['metrics']['all']['rules']['pause'][m]['errors']<s['metrics']['all']['rules']['official'][m]['errors'] for s in meetings.values()) for m in ['cer','wer']}
    value={'updated_at':r.now(),'completed_meetings':len(meetings),'total_meetings':10,'first_meeting_excluded':FIRST,
           'total_metrics':totals,'improved_meetings':improved,'meetings':meetings,'new_qualified_hours':0}
    r.save(OUT/'summary.json',value);return value


def publish(stage,rid=None,done=0,total=0,error=None):
    summary=aggregate()
    state={'updated_at':r.now(),'stage':stage,'current_meeting':rid,'current_completed_segments':done,
           'current_total_segments':total,'completed_meetings':summary['completed_meetings'],'total_meetings':10,
           'pid':os.getpid(),'error':error}
    r.save(OUT/'status.json',state)
    begin,end='<!-- aishell4-pause-validation -->','<!-- /aishell4-pause-validation -->'
    block=f'''{begin}
## AISHELL-4 其余10场可靠停顿切分验证

更新时间：{r.now()}；状态 `{stage}`；完成会议 {summary['completed_meetings']}/10；当前 `{rid or '—'}`，片段 {done}/{total}。
复用此前固定停顿规则（15–25s上下文、≥0.4s VAD间隔且能量低≥6dB；≥1.5s长停顿可提前切；缺少停顿使用已标记的长度兜底）。不按说话人/重叠/SED变化切片，不按参考文字调参。
范围仅其余10场AISHELL-4开发会议；首场不重跑、不混入验证汇总，封存会议不处理。每场完整音频覆盖一次，新段调用原Qwen ASR与Aligner，旧转写复用。已有官方事件/重叠标签保留；这10场没有新增模型SED/diarization推理，因为固定切分只依赖VAD与能量，不将未运行标注伪称已完成。
每场与自己的官方切片结果在相同共同时间块比较，全部参考计入；投影参考缺失会标记并跳过不完整参考的强制对齐，但不删CER/WER参考。WER使用固定jieba；不含说话人归属评分、不做语义豁免。部分完成时汇总仅覆盖已完成会议，不能与全部历史CER直接比较。

| 会话 | 新片段数 | 原CER → 新CER | 原WER → 新WER | 试听与证据 |
|---|---:|---:|---:|---|
'''
    for mid,s in summary['meetings'].items():
        v=s['metrics']['all']['rules'];block+=f"| {mid} | {s['new_segments']} | {v['official']['cer']['rate']:.2%} → {v['pause']['cer']['rate']:.2%} | {v['official']['wer']['rate']:.2%} → {v['pause']['wer']['rate']:.2%} | [对照](../evidence/capacity/aishell4_pause_validation/meetings/{mid}/review.html) · [统计](../evidence/capacity/aishell4_pause_validation/meetings/{mid}/summary.json) |\n"
    if summary['completed_meetings']:
        v=summary['total_metrics']['rules'];block+=f"\n已完成范围的微平均：CER **{v['official']['cer']['rate']:.4%}→{v['pause']['cer']['rate']:.4%}**，WER **{v['official']['wer']['rate']:.4%}→{v['pause']['wer']['rate']:.4%}**；CER改善{summary['improved_meetings']['cer']}场，WER改善{summary['improved_meetings']['wer']}场。所有异常输出保留计分。\n"
    block+='\n[实时状态](../evidence/capacity/aishell4_pause_validation/status.json) · [汇总](../evidence/capacity/aishell4_pause_validation/summary.json) · [协议](../evidence/capacity/aishell4_pause_validation/protocol.json) · [日志](../evidence/capacity/aishell4_pause_validation/processing.log)。不新增合格小时；既有人审与历史结果保留。\n'
    if error:block+='\n错误：'+error+'；保留断点。\n'
    block+=end
    p=ROOT/'data_registry/CAPACITY.md'
    with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);text=p.read_text()
        if begin in text:text=text[:text.index(begin)]+block+text[text.index(end)+len(end):]
        else:
            i=text.index('<!-- aishell4-pause-segmentation -->');text=text[:i]+block+'\n\n'+text[i:]
        text=re.sub(r'^最后修改：.*$',f'最后修改：{r.now()}（北京时间）。',text,count=1,flags=re.M)
        lines=text.splitlines()
        for i,line in enumerate(lines):
            if line.startswith('| zh07 |'):
                c=line.split('|');c[4]=c[4].split(' 其余10场停顿切分：')[0].rstrip()+f" 其余10场停顿切分：{summary['completed_meetings']}/10，{stage}，见最新章节。 "
                lines[i]='|'.join(c);break
        tmp=p.with_suffix('.md.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(p)


def process(rec,session,model):
    rid=rec['recording_id'];dest=OUT/'meetings'/rid;dest.mkdir(parents=True,exist_ok=True)
    paths=sorted((r.BASE/'rows/aishell4').glob(rid+'*.json'))
    rows=sorted([json.loads(p.read_text()) for p in paths],key=lambda x:(x['start_sample'],x['sample_id']))
    assert rows and all(x['collection_role']=='development' and not x['redacted'] for x in rows)
    assert r.sha(rec['normalized_audio_path'])==rec['normalized_audio_sha256']
    protected=paths+[r.BASE/'recordings/aishell4'/f'{rid}.json',Path(rec['normalized_audio_path'])]
    hashes={str(p):r.sha(p) for p in protected};r.freeze(dest/'input_hashes.json',hashes)
    if (dest/'summary.json').exists():
        assert json.loads((dest/'summary.json').read_text())['status']=='complete';return
    wave,sr=r.sf.read(rec['normalized_audio_path'],dtype='float32');assert sr==16000 and wave.ndim==1
    candidates=pause_candidates(wave,rec['vad_intervals_seconds']);cuts,why=select_cuts(wave,candidates)
    r.freeze(dest/'pause_candidates.json',candidates)
    parts,uncertain,unavailable=projected_references(cuts,rows)
    r.freeze(dest/'reference_projection.json',{'unavailable_source_rows':unavailable,'incomplete_segments':uncertain,
        'policy':'Skip incomplete reference alignment; retain full original references in scoring.'})
    segments=[]
    for i,(a,b) in enumerate(zip(cuts,cuts[1:])):
        segments.append({'segment_id':f'{rid}_{i:04d}','start_sample':a,'end_sample':b,'start_seconds':a/16000,
            'end_seconds':b/16000,'duration_seconds':(b-a)/16000,'start_reasons':why[a],
            'projected_reference_parts':parts[i],'reference_for_alignment':' '.join(x['text'] for x in parts[i]),
            'reference_projection_complete':i not in uncertain,
            'intersecting_source_ids':[x['sample_id'] for x in rows if a<x['end_sample'] and b>x['start_sample']],
            'source_overlap_present':any(x['other_speaker_overlap_seconds']>0 and a<x['end_sample'] and b>x['start_sample'] for x in rows),
            'sed_model_status':'not_run_not_required_for_this_segmentation','speaker_model_status':'not_run_not_required_for_this_segmentation'})
    r.freeze(dest/'segments.json',segments);outputs=[]
    audio_dir=AUDIO/rid;audio_dir.mkdir(parents=True,exist_ok=True)
    with r.sf.SoundFile(rec['normalized_audio_path']) as source:
        for i,s in enumerate(segments):
            path=dest/'rows'/f'{s["segment_id"]}.json'
            if path.exists():outputs.append(json.loads(path.read_text()));continue
            publish('ASR_and_dual_alignment',rid,i,len(segments))
            ap=audio_dir/f'{s["segment_id"]}.wav';source.seek(s['start_sample']);pcm=source.read(s['end_sample']-s['start_sample'],dtype='int16')
            if not ap.exists():r.sf.write(ap,pcm,16000,subtype='PCM_16')
            actual,rate=r.sf.read(ap,dtype='int16');assert rate==16000 and r.np.array_equal(pcm,actual)
            audio=ap.read_bytes();responses=dest/'responses'/s['segment_id'];ar=responses/'asr.json'
            if ar.exists():body=json.loads(ar.read_text())
            else:
                with io.BytesIO(audio) as stream:
                    resp=session.post('http://127.0.0.1:8002/v1/audio/transcriptions',files={'file':('audio.wav',stream,'audio/wav')},
                        data={'model':model,'language':'zh','response_format':'json'},timeout=(10,180))
                resp.raise_for_status();body=resp.json();r.save(ar,body)
            if not isinstance(body.get('text'),str):raise ValueError('ASR response lacks text')
            text=re.sub(r'^\s*(?:language\s+[^<\r\n]+)?<asr_text>','',body['text'],count=1).strip()
            ra=(r.align(session,audio,s['reference_for_alignment'],responses/'reference_alignment.json',s['duration_seconds'])
                if s['reference_projection_complete'] else {'status':'skipped_incomplete_projection','items':[]})
            aa=r.align(session,audio,text,responses/'asr_alignment.json',s['duration_seconds'])
            result=dict(s,transcript=text,audio_path=str(ap),audio_sha256=r.sha(ap),reference_alignment=ra,asr_alignment=aa)
            r.save(path,result);outputs.append(result)
            print(r.now(),rid,i+1,len(segments),flush=True)
    publish('scoring',rid,len(outputs),len(segments))
    blocks,metrics=evaluate(rows,outputs,cuts,dest)
    assert all(r.sha(p)==h for p,h in hashes.items())
    summary={'updated_at':r.now(),'status':'complete','recording_id':rid,'original_rows':len(rows),'new_segments':len(outputs),
        'audio_seconds':len(wave)/16000,'blocks':len(blocks),'metrics':metrics,
        'reference_alignment_status':dict(collections.Counter(x['reference_alignment']['status'] for x in outputs)),
        'asr_alignment_status':dict(collections.Counter(x['asr_alignment']['status'] for x in outputs)),
        'source_reference_projection_unavailable_rows':unavailable,
        'boundary_reasons':dict(collections.Counter(t for x in outputs for t in x['start_reasons'])),
        'empty_asr':sum(not x['transcript'] for x in outputs),
        'asr_repetition_screen':[{'segment_id':x['segment_id'],'duration_seconds':x['duration_seconds'],'characters':len(r.chars(x['transcript']))}
            for x in outputs if len(r.chars(x['transcript']))>max(100,20*x['duration_seconds'])],
        'new_qualified_hours':0,'all_source_rows_counted_once':True,'all_audio_frames_partitioned_once':len(wave)}
    export_review(dest,rec,blocks,outputs,summary)
    r.save(dest/'validation.json',{'input_files_unchanged':len(hashes),'all_new_pcm_matches_source':True,
        'all_source_rows_and_new_rows_counted_once':True,'same_reference_denominators':True})
    r.save(dest/'summary.json',summary)
    publish('meeting_complete',rid,len(outputs),len(outputs))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    publish('preflight')
    recs=[json.loads(p.read_text()) for p in sorted((r.BASE/'recordings/aishell4').glob('*.json'))]
    recs=[x for x in recs if x['recording_id']!=FIRST];assert len(recs)==10
    dev=ROOT/'data_registry/aishell4/candidates/manifest.development.jsonl'
    allowed={json.loads(line)['meeting_id'] for line in dev.read_text().splitlines() if line.strip()}
    assert {x['recording_id'] for x in recs}==allowed-{FIRST}
    protected=[r.BASE/'partition.json',r.BASE/'protocol.json',dev,ROOT/'data_registry/ASR_REVIEW.html']
    protected+=list((ROOT/'data_registry/aishell4/pilot_20261030').glob('*review*.json*'))
    protected+=list((ROOT/'evidence/capacity/aishell4_pause_segmentation').glob('*.json*'))
    hashes={str(p):r.sha(p) for p in protected};r.freeze(OUT/'protected_hashes.json',hashes)
    session=r.requests.Session();session.trust_env=False
    resp=session.get('http://127.0.0.1:8002/v1/models',timeout=30);resp.raise_for_status();model=resp.json()['data'][0]['id']
    resp=session.get('http://127.0.0.1:8010/health',timeout=30);resp.raise_for_status();aligner=resp.json()
    code=[Path(__file__),Path(__file__).with_name('pause_segmentation.py'),Path(r.__file__),ROOT/'DataFlow/dataflow/utils/speech/error_rates.py',ROOT/'DataFlow/dataflow/utils/speech/glyphs.py']
    r.freeze(OUT/'protocol.json',{'scope':[x['recording_id'] for x in recs],'first_meeting_excluded':FIRST,
        'parameters':RULES,'code_sha256':{str(p):r.sha(p) for p in code},'protected_hashes_sha256':r.sha(OUT/'protected_hashes.json'),
        'asr_model':model,'asr_language':'zh','asr_prompt':'','aligner':aligner,'scoring':r.scoring_normalization_protocol(),
        'tokenizer':{'jieba_version':r.importlib.metadata.version('jieba'),'HMM':False,'dictionary_sha256':r.sha(Path(r.jieba.__file__).parent/'dict.txt')},
        'source_projection_missing':'skip incomplete reference align only, retain full text in scoring',
        'sed_and_diarization':'not rerun; not needed for fixed pause cuts','sealed_meetings_processed':False,
        'aggregation':'micro-average over completed validation meetings only; no first-meeting tuning data included'})
    for rec in recs:process(rec,session,model)
    assert all(r.sha(p)==h for p,h in hashes.items())
    summary=aggregate();assert summary['completed_meetings']==10
    r.save(OUT/'validation.json',{'updated_at':r.now(),'all_10_meetings_complete':True,'protected_files_unchanged':len(hashes),
                                 'first_meeting_not_reprocessed':True,'sealed_not_processed':True})
    publish('complete')


if __name__=='__main__':
    try:main()
    except Exception as exc:
        publish('failed',error=f'{type(exc).__name__}: {exc}');traceback.print_exc();raise
