"""AMI/ICSI development-only, frozen AISHELL pause and conditional-retry experiment."""
import argparse
import collections
import fcntl
import html
from html.parser import HTMLParser
import io
import json
import os
from pathlib import Path
import re
import time
import traceback

from rapidfuzz.distance import Levenshtein
from pause_segmentation import RULES,pause_candidates,select_cuts,r

SOURCE=r.ROOT/'evidence/capacity/english_meeting_processing'
OUT=r.ROOT/'evidence/capacity/english_pause_validation'
NAMES=['official','pause','conditional']
LABELS={'official':'原来源切分＋Qwen','pause':'可靠停顿＋Qwen','conditional':'可靠停顿＋异常时1.1重试'}
MODEL='/data/lsr/models/Qwen3-ASR-1.7B'


def norm(t,rules=True):
    return r.normalize_text(t,language='en',normalize_numbers=rules,normalize_glyphs=rules)


def trigger(t,duration):
    return len(r.character_tokens(norm(t,False)))>max(100,20*duration)


def metric(ref,hyp):
    a,b=norm(ref),norm(hyp)
    result={}
    for name,x,y in [('wer',a.split(),b.split()),('cer',r.character_tokens(a),r.character_tokens(b))]:
        errors=Levenshtein.distance(x,y)
        result[name]={'errors':errors,'reference_units':len(x),'rate':errors/len(x) if x else None}
    return result


def totals():return {n:{m:{'errors':0,'reference_units':0} for m in ['wer','cer']} for n in NAMES}


def add(total,scores):
    for n in NAMES:
        for m in ['wer','cer']:
            for f in ['errors','reference_units']:total[n][m][f]+=scores[n][m][f]


def rates(total):
    for vals in total.values():
        for v in vals.values():v['rate']=v['errors']/v['reference_units'] if v['reference_units'] else None
    return total


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'manifest.json').exists():
        manifest=json.loads((OUT/'manifest.json').read_text())
        for p,h in manifest['protected_hashes'].items():assert r.sha(p)==h,p
        return manifest
    partition=json.loads((SOURCE/'partition.json').read_text());hashes={};tracks=[]
    for name in ['partition.json','protocol.json','summary.json']:hashes[str(SOURCE/name)]=r.sha(SOURCE/name)
    for ds in ['ami','icsi']:
        byrec=collections.defaultdict(list)
        for p in sorted((SOURCE/'rows'/ds).glob('*.json')):
            x=json.loads(p.read_text());assert x['collection_role']=='development' and not x['redacted']
            assert x['session_id'] in partition[ds]['development_sessions'] and x['session_id'] not in partition[ds]['sealed_sessions']
            byrec[x['recording_id']].append(x);hashes[str(p)]=r.sha(p)
        for rp in sorted((SOURCE/'recordings'/ds).glob('*.json')):
            rec=json.loads(rp.read_text());rid=rec['recording_id'];rows=sorted(byrec.pop(rid),key=lambda x:(x['start_sample'],x['sample_id']))
            assert rec['session_id'] in partition[ds]['development_sessions']
            assert r.sha(rec['normalized_audio_path'])==rec['normalized_audio_sha256']
            hashes[str(rp)]=r.sha(rp);hashes[rec['normalized_audio_path']]=rec['normalized_audio_sha256']
            wave,sr=r.sf.read(rec['normalized_audio_path'],dtype='float32');assert sr==16000 and len(wave)==rec['frames'] and wave.ndim==1
            candidates=pause_candidates(wave,rec['vad_intervals_seconds']);cuts,why=select_cuts(wave,candidates)
            assert all(0<=x['start_sample']<x['end_sample']<=len(wave) for x in rows)
            segments=[{'segment_id':f'{rid}_pause_{i:05d}','start_sample':a,'end_sample':b,'start_seconds':a/16000,'end_seconds':b/16000,'duration_seconds':(b-a)/16000,'start_reasons':why[a]} for i,(a,b) in enumerate(zip(cuts,cuts[1:]))]
            dest=OUT/'tracks'/ds/rid
            r.freeze(dest/'segments.json',segments);r.freeze(dest/'pause_candidates.json',candidates)
            r.freeze(dest/'old_rows.json',rows)
            common=r.common_blocks(cuts,rows);blocks=[];seen_old=[];seen_new=[]
            for i,(a,b) in enumerate(common):
                old=[x for x in rows if a<=x['start_sample'] and x['end_sample']<=b];new=[x for x in segments if a<=x['start_sample'] and x['end_sample']<=b]
                ids=[x['sample_id'] for x in old];newids=[x['segment_id'] for x in new];seen_old+=ids;seen_new+=newids
                blocks.append({'block_id':i,'start_seconds':a/16000,'end_seconds':b/16000,'old_ids':ids,'new_ids':newids,
                               'reference':' '.join(x['reference_lexical'] for x in old),'official':' '.join(x['transcript'] for x in old),
                               'contains_source_overlap':any(x['other_speaker_overlap_seconds']>0 for x in old),
                               'event_only_rows':sum(x['reference_applicability']=='event_only' for x in old)})
            assert collections.Counter(seen_old)==collections.Counter(x['sample_id'] for x in rows)
            assert collections.Counter(seen_new)==collections.Counter(x['segment_id'] for x in segments)
            r.freeze(dest/'blocks.json',blocks)
            for filename in ['segments.json','pause_candidates.json','old_rows.json','blocks.json']:hashes[str(dest/filename)]=r.sha(dest/filename)
            tracks.append({'dataset':ds,'recording_id':rid,'session_id':rec['session_id'],'normalized_audio_path':rec['normalized_audio_path'],'normalized_audio_sha256':rec['normalized_audio_sha256'],
                           'frames':rec['frames'],'duration_seconds':rec['duration_seconds'],'old_rows':len(rows),'new_segments':len(segments),'blocks':len(blocks)})
            print('prepared',ds,rid,len(segments),flush=True)
        assert not byrec
    # Interleave benchmarks to expose per-benchmark failures early without changing segments.
    tracks=sorted(tracks,key=lambda x:(x['session_id'],x['dataset'],x['recording_id']))
    for p in [Path(__file__),Path(r.__file__),Path(__file__).with_name('pause_segmentation.py'),r.ROOT/'DataFlow/dataflow/utils/speech/error_rates.py']:
        hashes[str(p)]=r.sha(p)
    manifest={'created_at':r.now(),'tracks':tracks,'total_segments':sum(x['new_segments'] for x in tracks),'protected_hashes':hashes,
              'scope':{ds:{'meetings':len({x['session_id'] for x in tracks if x['dataset']==ds}),'tracks':sum(x['dataset']==ds for x in tracks),
                           'old_rows':sum(x['old_rows'] for x in tracks if x['dataset']==ds),'new_segments':sum(x['new_segments'] for x in tracks if x['dataset']==ds),
                           'track_hours':sum(x['duration_seconds'] for x in tracks if x['dataset']==ds)/3600} for ds in ['ami','icsi']}}
    assert manifest['scope']['ami']['old_rows']==5059 and manifest['scope']['icsi']['old_rows']==7339
    r.freeze(OUT/'manifest.json',manifest)
    r.freeze(OUT/'protocol.json',{'created_at':manifest['created_at'],'manifest_sha256':r.sha(OUT/'manifest.json'),'rules':RULES,
        'scope':manifest['scope'],'model':MODEL,'language':'en','baseline':'Original source-clip Qwen transcripts cached; recompute on same common blocks, no new baseline calls.',
        'audio':'Reuse original normalized tracks and VAD/signal diagnostics. AMI individual headset tracks; ICSI official mixed interaction. Each track frame exactly once. AMI multi-track hours are not unique meeting capacity.',
        'trigger':'len(character_tokens(normalize_text(default_text, language=en, normalize_numbers=False, normalize_glyphs=False))) > max(100,20*duration_seconds). Frozen AISHELL threshold; may flag fast English, not a complete repetition detector.',
        'retry':'Exactly one repetition_penalty=1.1 request only when original new-segment output flags; no score-based selection; always choose retry including empty or still anomalous response; retain both.',
        'scoring':'Current shared numeric/glyph normalization, English whitespace word tokens, CER ignores whitespace. Full common blocks never split old or new clips. All original rows/references included once, including event-only diagnostic clips: absent reference has zero units, output counts insertions. Primary differs from historic lexical-only per-clip WER. Also report reference-present/empty blocks.',
        'limitations':'AMI headset bleed can produce other-speaker words absent in target reference. ICSI reference serialized by source start, no speaker-attributed/cpWER claim. No model SED, diarization, source separation, new forced alignment, or semantic judge; this is segmentation/ASR paired scoring, not a new alignment acceptance run.',
        'holdout':'Sealed sessions excluded; no source, original output or manual review edits.'})
    return manifest


def aggregate(manifest):
    data={ds:{'metrics':totals(),'reference_present':totals(),'reference_empty':totals(),'tracks':{},'sessions':{},'retry_count':0,'still_flagged':0} for ds in ['ami','icsi']}
    for t in manifest['tracks']:
        p=OUT/'tracks'/t['dataset']/t['recording_id']/'summary.json'
        if not p.exists():continue
        s=json.loads(p.read_text());ds=data[t['dataset']];ds['tracks'][t['recording_id']]=s
        for g in ['metrics','reference_present','reference_empty']:add(ds[g],s[g])
        ds['retry_count']+=s['retry_count'];ds['still_flagged']+=s['still_flagged']
        session=ds['sessions'].setdefault(t['session_id'],{'metrics':totals(),'completed_tracks':0});add(session['metrics'],s['metrics']);session['completed_tracks']+=1
    for ds in data.values():
        for g in ['metrics','reference_present','reference_empty']:rates(ds[g])
        for session in ds['sessions'].values():rates(session['metrics'])
    value={'updated_at':r.now(),'datasets':data,'completed_tracks':sum(len(x['tracks']) for x in data.values()),'total_tracks':len(manifest['tracks']),'scope':manifest['scope']}
    r.save(OUT/'summary.json',value);return value


def publish(manifest,stage,done,current=None,error=None):
    r.save(OUT/'status.json',{'updated_at':r.now(),'stage':stage,'completed_segments':done,'total_segments':manifest['total_segments'],'current':current,'pid':os.getpid(),'error':error})
    if done%50==0 or stage!='ASR':print(r.now(),stage,done,current,error or '',flush=True)


def update_docs(manifest,stage):
    s=aggregate(manifest);marker='<!-- english-pause-validation -->';end='<!-- /english-pause-validation -->'
    lines=[marker,'## AMI / ICSI：可靠停顿＋异常长输出时1.1重试',f'更新：{r.now()}；状态 `{stage}`；完成音轨 {s["completed_tracks"]}/{s["total_tracks"]}。',
      '用户授权验证AISHELL-4固定流程。AMI保持10场39条个人耳麦轨，ICSI保持6场6条官方混合轨，封存不处理；复用标准化/VAD/信号诊断，切分只看VAD和能量。≤25秒，优先15–25秒可靠停顿、≥1.5秒长停顿可提前切；不改固定阈值。新段默认Qwen英文ASR，原清洗字符数>max(100,20×秒数)时仅重试一次1.1，固定选重试文并保留原文，不看参考挑分。',
      '这是切分与ASR计分实验：不新增SED/说话人分离/强制对齐，也不改正式pipeline默认。AMI耳麦串音可能识别出非目标人讲话；ICSI按开始时间串行参考。每条音轨全部覆盖一次，轨时长不可作为多轨去重后的会议容量。新旧同共同时间块、完整参考与英文词规则；所有原行含纯事件行保留，无参考块的输出也算插入，不直接与历史词汇短句WER17.76%/42.88%混比。',
      '| 数据 | 已完成音轨 | 策略 | WER | CER |','|---|---:|---|---:|---:|']
    for name,ds in s['datasets'].items():
        for strategy in NAMES:
            m=ds['metrics'][strategy]
            def fmt(v):return f'{v["rate"]:.4%}（{v["errors"]}/{v["reference_units"]}）' if v['rate'] is not None else '待统计'
            lines.append(f'| {name.upper()} | {len(ds["tracks"])}/{manifest["scope"][name]["tracks"]} | {LABELS[strategy]} | {fmt(m["wer"])} | {fmt(m["cer"])} |')
    lines += ['未完成时上表仅覆盖完成音轨，不是全量结论。所有异常保留、不新增合格小时。',
              '[状态](../evidence/capacity/english_pause_validation/status.json) · [汇总](../evidence/capacity/english_pause_validation/summary.json) · [固定协议](../evidence/capacity/english_pause_validation/protocol.json) · [日志](../evidence/capacity/english_pause_validation/processing.log)。']
    if stage=='complete':lines+=['[试听与逐轨对照](../evidence/capacity/english_pause_validation/review.html) · [完整核验](../evidence/capacity/english_pause_validation/validation.json)。']
    lines+=[end];block='\n\n'.join(lines[:5])+'\n\n'+'\n'.join(lines[5:])
    p=r.ROOT/'data_registry/CAPACITY.md'
    with (r.ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);text=p.read_text()
        if marker in text:text=text[:text.index(marker)]+block+text[text.index(end)+len(end):]
        else:text=text.replace('<!-- aishell4-experiment-overview -->',block+'\n\n<!-- aishell4-experiment-overview -->',1)
        text=re.sub(r'^最后修改：.*$',f'最后修改：{r.now()}（北京时间）。',text,count=1,flags=re.M);p.write_text(text)


def request(session,pcm,path,penalty=None):
    if path.exists():return json.loads(path.read_text())
    stream=io.BytesIO();r.sf.write(stream,pcm,16000,format='WAV',subtype='PCM_16');stream.seek(0)
    data={'model':MODEL,'language':'en','response_format':'json'}
    if penalty is not None:data['repetition_penalty']=penalty
    start=time.monotonic();response=session.post('http://127.0.0.1:8002/v1/audio/transcriptions',files={'file':('audio.wav',stream,'audio/wav')},data=data,timeout=(10,240))
    response.raise_for_status();body=response.json();assert isinstance(body.get('text'),str)
    raw=body['text'];text=re.sub(r'^\s*(?:language\s+[^<\r\n]+)?<asr_text>','',raw,count=1).strip()
    result={'body':body,'text':text,'request':data,'pcm16le_sha256':__import__('hashlib').sha256(pcm.tobytes()).hexdigest(),'elapsed_seconds':time.monotonic()-start,'updated_at':r.now()}
    r.save(path,result);return result


def score_track(t,dest):
    outputs={p.stem:json.loads(p.read_text()) for p in (dest/'rows').glob('*.json')};blocks=json.loads((dest/'blocks.json').read_text());scores=[];alltot=totals();present=totals();empty=totals()
    seen=[]
    for b in blocks:
        ids=b['new_ids'];seen+=ids
        hypotheses={'official':b['official'],'pause':' '.join(outputs[sid]['default_text'] for sid in ids),'conditional':' '.join(outputs[sid]['selected_text'] for sid in ids)}
        metrics={name:metric(b['reference'],h) for name,h in hypotheses.items()}
        for m in ['wer','cer']:assert len({metrics[n][m]['reference_units'] for n in NAMES})==1
        add(alltot,metrics);add(present if norm(b['reference']).split() else empty,metrics)
        scores.append({**b,'hypotheses':hypotheses,'scores':metrics})
    assert collections.Counter(seen)==collections.Counter(outputs.keys())
    (dest/'comparison.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in scores))
    s={'dataset':t['dataset'],'session_id':t['session_id'],'recording_id':t['recording_id'],'new_segments':len(outputs),'original_rows':t['old_rows'],'blocks':len(blocks),'metrics':rates(alltot),'reference_present':rates(present),'reference_empty':rates(empty),
       'retry_count':sum(x['retry_triggered'] for x in outputs.values()),'still_flagged':sum(x['selected_flag'] for x in outputs.values()),'status':'complete'}
    r.save(dest/'summary.json',s)


def table(metrics):
    def fmt(v):return f'{v["rate"]:.4%}（{v["errors"]}/{v["reference_units"]}）' if v['rate'] is not None else f'无参考分母；插入错误{v["errors"]}'
    return '<table><tr><th>策略</th><th>WER</th><th>CER</th></tr>'+''.join('<tr><td>'+LABELS[n]+'</td>'+''.join('<td>'+fmt(metrics[n][m])+'</td>' for m in ['wer','cer'])+'</tr>' for n in NAMES)+'</table>'


def finalize(manifest):
    s=aggregate(manifest);assert s['completed_tracks']==45
    H=html.escape;intro='<!doctype html><html lang="zh"><meta charset="utf-8"><style>body{font:16px system-ui;max-width:1200px;margin:30px auto;line-height:1.6}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px}pre{white-space:pre-wrap}details{border:1px solid #ccc;padding:10px;margin:10px}</style>'
    page=[intro,'<h1>AMI / ICSI：可靠停顿＋异常重试</h1><p>同音轨、同完整参考与共同计分块。原结果缓存，新切分Qwen英文ASR，异常长输出仅重试一次1.1。所有事件行与无参考块均保留并计插入；不可与旧词汇短句分数直接混比。AMI耳麦串音和ICSI重叠序列仍可能导致错误。无新SED/说话人/对齐，机器计分不等于人工验收。</p>']
    audit={};links=[];verified=0
    for ds,stats in s['datasets'].items():
        page += [f'<h2>{ds.upper()}</h2>',table(stats['metrics']),'<h3>无词汇参考时间块</h3>',table(stats['reference_empty'])]
        audit[ds]=totals()
    for t in manifest['tracks']:
        dest=OUT/'tracks'/t['dataset']/t['recording_id'];blocks=[json.loads(x) for x in (dest/'comparison.jsonl').read_text().splitlines()]
        segments=json.loads((dest/'segments.json').read_text());rows=[json.loads((dest/'rows'/(x['segment_id']+'.json')).read_text()) for x in segments]
        assert segments[0]['start_sample']==0 and segments[-1]['end_sample']==t['frames']
        assert all(a['end_sample']==b['start_sample'] for a,b in zip(segments,segments[1:]))
        assert collections.Counter(i for b in blocks for i in b['new_ids'])==collections.Counter(x['segment_id'] for x in segments)
        assert collections.Counter(i for b in blocks for i in b['old_ids'])==collections.Counter(x['sample_id'] for x in json.loads((dest/'old_rows.json').read_text()))
        with r.sf.SoundFile(t['normalized_audio_path']) as source:
            for seg,row in zip(segments,rows):
                assert row['selected_text']==(row['retry_text'] if row['retry_triggered'] else row['default_text'])
                assert row['retry_triggered']==trigger(row['default_text'],seg['duration_seconds'])
                source.seek(seg['start_sample']);pcm=source.read(seg['end_sample']-seg['start_sample'],dtype='int16');sha=__import__('hashlib').sha256(pcm.tobytes()).hexdigest()
                for name in ['default','retry'] if row['retry_triggered'] else ['default']:
                    response=json.loads((dest/'responses'/seg['segment_id']/(name+'.json')).read_text());assert response['pcm16le_sha256']==sha
                    expected={'model':MODEL,'language':'en','response_format':'json'}
                    if name=='retry':expected['repetition_penalty']=1.1
                    assert response['request']==expected
                verified+=1
        tracktot=totals()
        for b in blocks:
            for name in NAMES:
                ref,hyp=norm(b['reference']),norm(b['hypotheses'][name])
                for m,a,z in [('wer',ref.split(),hyp.split()),('cer',r.character_tokens(ref),r.character_tokens(hyp))]:
                    ops=Levenshtein.editops(a,z);assert len(ops)==b['scores'][name][m]['errors'] and len(a)==b['scores'][name][m]['reference_units']
            add(tracktot,b['scores']);add(audit[t['dataset']],b['scores'])
        assert rates(tracktot)==json.loads((dest/'summary.json').read_text())['metrics']
        trackpage=[intro,f'<h1>{H(t["recording_id"])}</h1>',table(tracktot)]
        for b in sorted(blocks,key=lambda x:x['scores']['conditional']['wer']['errors']-x['scores']['official']['wer']['errors'],reverse=True):
            url=os.path.relpath(t['normalized_audio_path'],dest)+f'#t={b["start_seconds"]},{b["end_seconds"]}'
            trackpage += [f'<details><summary>块{b["block_id"]} {b["start_seconds"]:.2f}–{b["end_seconds"]:.2f}s</summary><audio controls preload="none" src="{H(url)}"></audio>',table(b['scores']),'<p>参考：'+H(b['reference'])+'</p>']
            for name in NAMES:
                text=b['hypotheses'][name];display=text if len(text)<2200 else text[:1500]+'\n……完整文本见comparison.jsonl……\n'+text[-150:]
                trackpage.append('<p>'+LABELS[name]+'</p><pre>'+H(display)+'</pre>')
            trackpage.append('</details>')
        (dest/'review.html').write_text('\n'.join(trackpage)+'</html>');links.append(dest/'review.html')
        page.append(f'<p><a href="tracks/{t["dataset"]}/{t["recording_id"]}/review.html">{t["dataset"]} / {t["recording_id"]}</a></p>')
    for ds in audit:assert rates(audit[ds])==s['datasets'][ds]['metrics']
    assert verified==manifest['total_segments']
    assert all(r.sha(p)==h for p,h in manifest['protected_hashes'].items())
    (OUT/'review.html').write_text('\n'.join(page)+'</html>');links.append(OUT/'review.html')
    for p in links:
        class Links(HTMLParser):
            def handle_starttag(self,tag,attrs):
                for k,v in attrs:
                    if k in {'src','href'}:assert (p.parent/v.split('#')[0]).resolve().is_file()
        Links().feed(p.read_text())
    r.save(OUT/'validation.json',{'updated_at':r.now(),'tracks':45,'all_new_segments':verified,'all_source_rows_counted_once':True,'all_new_audio_frames_partition_once':True,'all_uploaded_pcm_hashes_verified':True,'source_hashes_unchanged':len(manifest['protected_hashes']),
                                'all_three_denominators_equal':True,'editops_distance_counts_agree':True,'all_track_dataset_totals_verified':True,'conditional_selections_verified':True,'review_links_verified':True,'sealed_not_processed':True,'new_sed_or_alignment':False})
    update_docs(manifest,'complete')
    context=r.ROOT/'RECOVERED_CONTEXT.md';text=context.read_text();marker='<!-- english-pause-current -->';end='<!-- /english-pause-current -->'
    lines=[marker,f'更新：{r.now()}。AMI/ICSI可靠停顿＋条件重试实验完成，范围AMI10场39耳麦轨、ICSI6场6混合轨，共{verified}新段；固定AISHELL停顿规则，en词级WER；原ASR缓存，新段仅异常长输出时1.1重试。完整轨/所有原行含事件计分、空参考输出算插入；同共同块，不能与旧词汇短句主分数混比。无新SED/说话人/强制对齐、封存不处理，非正式pipeline参数改动。']
    for ds,d in s['datasets'].items():lines.append(ds+' 原→停顿→条件 WER '+ '→'.join(f'{d["metrics"][n]["wer"]["rate"]:.4%}' for n in NAMES)+'，CER '+ '→'.join(f'{d["metrics"][n]["cer"]["rate"]:.4%}' for n in NAMES))
    lines += ['证据evidence/capacity/english_pause_validation/；CAPACITY已更新，review.html逐轨试听、validation.json完整核验。不要重复启动；源证据保留，未增加合格容量。',end];block='\n'.join(lines)
    if marker in text:text=text[:text.index(marker)]+block+text[text.index(end)+len(end):]
    else:first,rest=text.split('\n',1);text=first+'\n\n'+block+'\n'+rest
    context.write_text(text)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=prepare()
    if args.prepare:
        publish(manifest,'prepared',0);update_docs(manifest,'prepared');print(json.dumps(manifest['scope'],indent=2));return
    done=0;session=r.requests.Session();session.trust_env=False
    try:
        update_docs(manifest,'running')
        for t in manifest['tracks']:
            dest=OUT/'tracks'/t['dataset']/t['recording_id'];segments=json.loads((dest/'segments.json').read_text())
            if (dest/'summary.json').exists():done+=len(segments);continue
            with r.sf.SoundFile(t['normalized_audio_path']) as source:
                for seg in segments:
                    sid=seg['segment_id'];rp=dest/'rows'/(sid+'.json')
                    if rp.exists():done+=1;continue
                    publish(manifest,'ASR',done,sid)
                    source.seek(seg['start_sample']);pcm=source.read(seg['end_sample']-seg['start_sample'],dtype='int16');assert len(pcm)==seg['end_sample']-seg['start_sample']
                    default=request(session,pcm,dest/'responses'/sid/'default.json');flag=trigger(default['text'],seg['duration_seconds'])
                    retry=request(session,pcm,dest/'responses'/sid/'retry.json',1.1) if flag else None
                    selected=retry['text'] if flag else default['text']
                    r.save(rp,{**seg,'default_text':default['text'],'retry_triggered':flag,'retry_text':retry['text'] if retry else None,'selected_text':selected,'selected_flag':trigger(selected,seg['duration_seconds'])});done+=1
            score_track(t,dest);publish(manifest,'track_complete',done,t['recording_id']);update_docs(manifest,'running')
        publish(manifest,'final_validation',done);finalize(manifest);publish(manifest,'complete',done)
    except Exception as exc:
        publish(manifest,'failed',done,error=str(exc));update_docs(manifest,'failed');traceback.print_exc();raise


if __name__=='__main__':main()
