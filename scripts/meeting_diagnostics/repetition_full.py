"""Full AISHELL-4 development comparison: cached default, conditional retry, all-1.1."""
import collections
import fcntl
import html
from html.parser import HTMLParser
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

import resegment as r

BASE = r.ROOT / 'evidence/capacity/aishell4_pause_validation'
FIRST = r.ROOT / 'evidence/capacity/aishell4_pause_segmentation'
OUT = BASE / 'repetition_full'
MODEL = '/data/lsr/models/Qwen3-ASR-1.7B'
DATA = {'model':MODEL,'language':'zh','response_format':'json','repetition_penalty':1.1}
NAMES = ['default','conditional','all_1_1']
LABELS = {'default':'原参数','conditional':'仅异常长输出重试1.1','all_1_1':'所有片段1.1'}


def clean(text):
    return re.sub(r'^\s*(?:language\s+[^<\r\n]+)?<asr_text>','',text,count=1).strip()


def flagged(text,duration):
    return len(r.chars(text)) > max(100,20*duration)


def policy_texts(original,retry,duration):
    return {'default':original,'conditional':retry if flagged(original,duration) else original,'all_1_1':retry}


def load_sources():
    sources=[(r.RID,FIRST)]+[(p.name,p) for p in sorted((BASE/'meetings').iterdir()) if p.is_dir()]
    meetings={};hashes={};baseline_ids=[]
    for rid,dest in sources:
        rows={p.stem:json.loads(p.read_text()) for p in sorted((dest/'rows').glob('*.json'))}
        blocks=[json.loads(line) for line in (dest/'comparison.jsonl').read_text().splitlines()]
        for b in blocks:
            b['ids']=b['member_ids']['pause'] if dest==FIRST else b['new_segment_ids']
            baseline_ids.extend(b['ids'])
            assert ' '.join(rows[sid]['transcript'] for sid in b['ids'])==b['hypotheses']['pause']
        assert collections.Counter(sid for b in blocks for sid in b['ids'])==collections.Counter(rows.keys())
        oldids=[sid for b in blocks for sid in (b['member_ids']['official'] if dest==FIRST else b['old_sample_ids'])]
        assert len(oldids)==len(set(oldids))
        for sid in oldids:
            source_row=r.BASE/'rows/aishell4'/(sid+'.json');old=json.loads(source_row.read_text())
            assert old['collection_role']=='development' and not old['redacted']
            hashes[str(source_row)]=r.sha(source_row)
        recpath=r.BASE/'recordings/aishell4'/(rid+'.json');rec=json.loads(recpath.read_text())
        ordered=sorted(rows.values(),key=lambda x:x['start_sample'])
        assert ordered[0]['start_sample']==0 and ordered[-1]['end_sample']==rec['frames']
        assert all(x['end_sample']==y['start_sample'] for x,y in zip(ordered,ordered[1:]))
        paths=[dest/'comparison.jsonl',dest/'summary.json',recpath]+list((dest/'rows').glob('*.json'))
        for x in ordered:
            ap=Path(x['audio_path']);assert r.sha(ap)==x['audio_sha256'];hashes[str(ap)]=x['audio_sha256']
        for path in paths:hashes[str(path)]=r.sha(path)
        meetings[rid]={'rows':rows,'blocks':blocks,'recording':rec,'old_rows':len(oldids),'source_dir':str(dest)}
    assert len(meetings)==11 and len(baseline_ids)==1182 and len(set(baseline_ids))==1182
    for path in [Path(__file__),Path(r.__file__),r.ROOT/'DataFlow/dataflow/utils/speech/error_rates.py']:
        hashes[str(path)]=r.sha(path)
    return meetings,hashes


def progress(stage,done,total,current=None,error=None):
    state={'updated_at':r.now(),'stage':stage,'completed_segments':done,'total_segments':total,
           'current_segment':current,'pid':os.getpid(),'error':error}
    r.save(OUT/'status.json',state)
    if done%25==0 or stage!='ASR':print(json.dumps(state,ensure_ascii=False),flush=True)


def cached_response(sid,audio_hash):
    candidates=[(BASE/'repetition_validation/responses'/(sid+'.json'),BASE/'repetition_validation/requests'/(sid+'.json'))]
    if sid=='20200620_M_R002S04C01_0088':
        candidates.append((BASE/'repetition_probe/penalty_only.json',BASE/'repetition_probe/penalty_only.request.json'))
    for response,request in candidates:
        if not response.exists() or not request.exists():continue
        metadata=json.loads(request.read_text())
        if metadata['data']==DATA and metadata['audio_sha256']==audio_hash:
            return response,request
    return None


def add_totals(totals,scores):
    for name in NAMES:
        for metric in ['cer','wer']:
            for field in ['errors','reference_units']:
                totals[name][metric][field]+=scores[name][metric][field]


def empty_totals():
    return {n:{m:{'errors':0,'reference_units':0} for m in ['cer','wer']} for n in NAMES}


def rates(totals):
    for values in totals.values():
        for value in values.values():value['rate']=value['errors']/value['reference_units'] if value['reference_units'] else None
    return totals


def evaluate(meetings,outputs):
    blocks=[];by_meeting={};aggregates={g:empty_totals() for g in ['all_11','other_10','first_meeting','baseline_flagged_blocks','baseline_unflagged_blocks']}
    for rid,meeting in meetings.items():
        total=empty_totals()
        for b in meeting['blocks']:
            hyps={name:' '.join(outputs[sid]['texts'][name] for sid in b['ids']) for name in NAMES}
            scores={name:r.metric(b['reference'],hyp,True) for name,hyp in hyps.items()}
            assert scores['default']==b['scores']['rules']['pause']
            for metric in ['cer','wer']:assert len({scores[name][metric]['reference_units'] for name in NAMES})==1
            hasflag=any(outputs[sid]['baseline_flag'] for sid in b['ids'])
            add_totals(total,scores)
            for group in ['all_11','first_meeting' if rid==r.RID else 'other_10','baseline_flagged_blocks' if hasflag else 'baseline_unflagged_blocks']:
                add_totals(aggregates[group],scores)
            blocks.append({'recording_id':rid,'block_id':b['block_id'],'start_seconds':b['start_seconds'],'end_seconds':b['end_seconds'],
                           'segment_ids':b['ids'],'reference':b['reference'],'hypotheses':hyps,'scores':scores,'baseline_flagged':hasflag})
        by_meeting[rid]={'segments':len(meeting['rows']),'blocks':len(meeting['blocks']),'metrics':rates(total)}
    for group in aggregates:rates(aggregates[group])
    summary={'updated_at':r.now(),'stage':'complete','segments':len(outputs),'meetings':by_meeting,'aggregates':aggregates,
             'baseline_flagged_segments':sum(x['baseline_flag'] for x in outputs.values()),
             'new_flagged_segments':sum(x['retry_flag'] for x in outputs.values()),
             'new_flags_from_unflagged':sum(x['retry_flag'] and not x['baseline_flag'] for x in outputs.values()),
             'cached_prior_penalty_responses':sum(x['provenance']=='prior_experiment' for x in outputs.values()),
             'new_request_responses':sum(x['provenance']=='new_request' for x in outputs.values()),
             'total_audio_hours':sum(x['duration_seconds'] for x in outputs.values())/3600,
             'block_changes':{name:{metric:{direction:sum((1 if b['scores'][name][metric]['errors']>b['scores']['conditional'][metric]['errors'] else -1 if b['scores'][name][metric]['errors']<b['scores']['conditional'][metric]['errors'] else 0)==sign for b in blocks)
                for direction,sign in [('better',-1),('same',0),('worse',1)]} for metric in ['cer','wer']} for name in ['all_1_1']}}
    (OUT/'comparison.jsonl').write_text(''.join(json.dumps(b,ensure_ascii=False)+'\n' for b in blocks))
    r.save(OUT/'summary.json',summary)
    return summary,blocks


def export(summary,blocks,outputs,meetings):
    H=html.escape
    intro='<!doctype html><html lang="zh"><meta charset="utf-8"><style>body{font:16px system-ui;max-width:1200px;margin:30px auto;line-height:1.6}table{border-collapse:collapse;width:100%}th,td{border:1px solid #bbb;padding:8px}pre{white-space:pre-wrap}details{border:1px solid #ccc;padding:10px;margin:10px 0}</style>'
    def table(metrics):
        def cell(value):
            rate=f'{value["rate"]:.4%}' if value['rate'] is not None else '无参考分母'
            return f'<td>{rate}（{value["errors"]}/{value["reference_units"]}）</td>'
        return '<table><tr><th>策略</th><th>CER</th><th>WER</th></tr>'+''.join('<tr><td>'+LABELS[n]+'</td>'+''.join(cell(metrics[n][m]) for m in ['cer','wer'])+'</tr>' for n in NAMES)+'</table>'
    page=[intro,'<title>AISHELL-4全开发集重复惩罚对照</title><h1>AISHELL-4：全量策略对照</h1>',
          '<p>11场开发会议、1182段；首场曾用于试验，另列其余10场结果。封存集未处理。三种策略同音频、同完整参考、同冻结共同时间块；原始默认ASR复用缓存。条件重试只用原输出字符数&gt;max(100,20×秒数)触发，不看参考或分数；五个触发片段固定使用1.1重试文，不挑最佳结果。未新跑SED、说话人分离或强制对齐。重试产生的任何异常仍保留计分。</p>',
          '<h2>全部11场微平均</h2>',table(summary['aggregates']['all_11']),'<h2>其余10场（排除最初试验场）</h2>',table(summary['aggregates']['other_10']),
          '<p><a href="protocol.json">固定协议</a> · <a href="summary.json">完整统计</a> · <a href="validation.json">核验</a></p>',
          '<table><tr><th>会议</th><th>片段数</th><th>原CER</th><th>条件重试CER</th><th>全量1.1 CER</th></tr>']
    for rid,s in summary['meetings'].items():
        page.append(f'<tr><td><a href="meetings/{rid}.html">{rid}</a></td><td>{s["segments"]}</td>'+''.join(f'<td>{s["metrics"][n]["cer"]["rate"]:.4%}</td>' for n in NAMES)+'</tr>')
        dest=OUT/'meetings'/(rid+'.html');dest.parent.mkdir(parents=True,exist_ok=True)
        mp=[intro,f'<h1>{rid}</h1>',table(s['metrics']),'<p>按全量1.1相对条件重试新增字符错误降序排列。原文和重试文均保留。</p>']
        for b in sorted([b for b in blocks if b['recording_id']==rid],key=lambda b:b['scores']['all_1_1']['cer']['errors']-b['scores']['conditional']['cer']['errors'],reverse=True):
            url=os.path.relpath(meetings[rid]['recording']['normalized_audio_path'],dest.parent)+f'#t={b["start_seconds"]},{b["end_seconds"]}'
            mp.append(f'<details><summary>块{b["block_id"]} {b["start_seconds"]:.2f}–{b["end_seconds"]:.2f}s</summary><audio controls preload="none" src="{H(url)}"></audio>'+table(b['scores'])+'<p>参考：'+H(b['reference'])+'</p>')
            for sid in b['segment_ids']:
                x=outputs[sid];url=os.path.relpath(x['audio_path'],dest.parent)
                mp.append(f'<details><summary>{sid}；原异常标记={x["baseline_flag"]}，重试异常标记={x["retry_flag"]}</summary><audio controls preload="none" src="{H(url)}"></audio>')
                for name in ['default','all_1_1']:
                    text=x['texts'][name];display=text if len(text)<1800 else text[:1200]+'\n……页面折叠，完整文字见JSON……\n'+text[-150:]
                    mp.append(f'<h4>{LABELS[name]}</h4><pre>{H(display)}</pre>')
                mp.append(f'<a href="../rows/{sid}.json">完整原文与重试文</a></details>')
            mp.append('</details>')
        dest.write_text('\n'.join(mp)+'</html>')
    (OUT/'review.html').write_text('\n'.join(page)+'</table></html>')


def finalize(summary,blocks,outputs,hashes):
    assert all(r.sha(p)==h for p,h in hashes.items())
    assert len(outputs)==1182 and len(blocks)==383
    assert collections.Counter(sid for b in blocks for sid in b['segment_ids'])==collections.Counter(outputs.keys())
    for x in outputs.values():assert x['texts']==policy_texts(x['texts']['default'],x['texts']['all_1_1'],x['duration_seconds'])
    for name in NAMES:
        for metric in ['cer','wer']:
            for field in ['errors','reference_units']:
                assert sum(b['scores'][name][metric][field] for b in blocks)==summary['aggregates']['all_11'][name][metric][field]
    for page in [OUT/'review.html',*sorted((OUT/'meetings').glob('*.html'))]:
        class Links(HTMLParser):
            def handle_starttag(self,tag,attrs):
                for k,v in attrs:
                    if k in {'href','src'} and v!='validation.json':assert (page.parent/v.split('#')[0]).resolve().is_file(),v
        Links().feed(page.read_text())
    r.save(OUT/'validation.json',{'updated_at':r.now(),'protected_files_unchanged':len(hashes),'all_1182_rows_uniquely_scored':True,
           'all_383_common_blocks_retained':True,'all_three_reference_denominators_equal':True,'all_totals_verified':True,
           'conditional_policy_independently_verified':True,'all_audio_hashes_unchanged':True,'review_links_valid':True,
           'development_only':True,'sealed_not_processed':True,'reference_never_sent_to_asr':True,'sed_or_alignment_rerun':False,
           'baseline_note':'Original default transcripts cached; no new default ASR. Frozen exact audio/parameters reused for prior 1.1 responses.'})
    def fmt(group):
        totals=summary['aggregates'][group]
        return '\n'.join('| '+LABELS[n]+' | '+' | '.join(f'{totals[n][m]["rate"]:.4%}（{totals[n][m]["errors"]}/{totals[n][m]["reference_units"]}）' for m in ['cer','wer'])+' |' for n in NAMES)
    marker='<!-- aishell4-repetition-full -->';end='<!-- /aishell4-repetition-full -->'
    note=f'''{marker}
## AISHELL-4 全开发集：条件重试与全量重复惩罚

更新：{r.now()}；11场、1182段、383个固定共同计分块全部完成。用户要求两种策略在完整样本上对比：原参数基线、仅异常长输出重试1.1、全量1.1。原参数全部复用；此前相同音频与参数的{summary['cached_prior_penalty_responses']}条1.1响应复用，其余{summary['new_request_responses']}条新调用。首场也纳入，但另列其余10场，封存核验集不处理。无新增SED/diarization/对齐。

条件重试固定规则：清洗后字符数 > max(100,20×音频秒数)，与此前长输出筛查一致；全1182段均检查，触发{summary['baseline_flagged_segments']}段，仅它们选用1.1结果。不看参考或CER选重试结果、不删异常词，不是完整幻觉/重复检测器。全量1.1后长输出标记{summary['new_flagged_segments']}段，其中原正常长度片段新出现标记{summary['new_flags_from_unflagged']}段，均照常计分。

全部11场（相同参考与分母，微平均）：

| 策略 | CER | WER |
|---|---:|---:|
{fmt('all_11')}

其余10场（排除最初试验场，仍包含此前小对照样本，不是未接触过的测试集）：

| 策略 | CER | WER |
|---|---:|---:|
{fmt('other_10')}

所有参考及输出唯一计入、分母、分组累计、条件选择、音频及源文件哈希、试听链接核验通过。原主结果/人工证据不覆盖，本节作为新的策略对照。该实验不等于生产operator/pipeline默认参数已改变，也不新增合格小时。

[全量试听与逐场表](../evidence/capacity/aishell4_pause_validation/repetition_full/review.html) · [统计](../evidence/capacity/aishell4_pause_validation/repetition_full/summary.json) · [验证](../evidence/capacity/aishell4_pause_validation/repetition_full/validation.json)。
{end}'''
    path=r.ROOT/'data_registry/CAPACITY.md';text=path.read_text()
    if marker in text:text=text[:text.index(marker)]+note+text[text.index(end)+len(end):]
    else:text=text.replace('<!-- aishell4-pause-validation -->',note+'\n\n<!-- aishell4-pause-validation -->',1)
    text=re.sub(r'^最后修改：.*$',f'最后修改：{r.now()}（北京时间）。',text,count=1,flags=re.M);path.write_text(text)
    path=r.ROOT/'RECOVERED_CONTEXT.md';text=path.read_text();marker='<!-- aishell4-repetition-full-current -->';end='<!-- /aishell4-repetition-full-current -->'
    t=summary['aggregates']['all_11'];note=f'''{marker}
更新：{r.now()}。用户授权AISHELL-4两种重复处理策略全样本对照。11开发会议1182停顿片段、383原共同块完成，原默认ASR缓存/原参考完整保留；仅1.1新推理，条件策略复用相同结果。默认/条件/全1.1 CER分别 {' / '.join(f"{t[n]['cer']['rate']:.4%}" for n in NAMES)}，WER分别 {' / '.join(f"{t[n]['wer']['rate']:.4%}" for n in NAMES)}；同分母。原长输出阈值len(chars)>max(100,20*秒数)，全量检查触发{summary['baseline_flagged_segments']}段；不参考驱动选择。首场曾调试，other_10另列。无新SED/对齐、封存不处理、无正式operator默认改变。证据evidence/capacity/aishell4_pause_validation/repetition_full/含协议、所有原/重试文、完整共同块、汇总/试听/验证；CAPACITY已有结果。任务完成无需重复启动。
{end}'''
    if marker in text:text=text[:text.index(marker)]+note+text[text.index(end)+len(end):]
    else:first,rest=text.split('\n',1);text=first+'\n\n'+note+'\n'+rest
    path.write_text(text)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    done=0
    try:
        if (OUT/'status.json').exists() and json.loads((OUT/'status.json').read_text())['stage']=='complete':
            print('Already complete; preserving existing results.');return
        progress('validating_inputs',0,1182)
        meetings,hashes=load_sources()
        protocol={'scope':'AISHELL-4 all 11 development meetings; 1182 reliable-pause clips; sealed excluded',
                  'request_data':DATA,'baseline':'Original default responses cached, no new ASR',
                  'conditional_trigger':'len(resegment.chars(original)) > max(100,20*duration_seconds)',
                  'conditional_selection':'Use exactly one 1.1 retry for flagged original outputs, regardless of reference/error score; keep all originals and retries. No text deduplication.',
                  'decoding':'No new token cap, no boundary change, no SED/diarization/alignment calls',
                  'evaluation':'Current fixed numeric/glyph rules and fixed jieba WER. Preserve full original comparison blocks/references. All three hypotheses use same denominators. Separate first meeting and other ten; no filtering of anomalies.',
                  'reuse':'Prior response allowed only with exact DATA and same audio SHA256; no new request for cached penalty results',
                  'source_directories':{rid:m['source_dir'] for rid,m in meetings.items()},'protected_hashes':hashes}
        r.freeze(OUT/'protocol.json',protocol)
        session=r.requests.Session();session.trust_env=False;outputs={}
        for rid,meeting in meetings.items():
            for sid,row in sorted(meeting['rows'].items()):
                progress('ASR',done,1182,sid)
                response_path=OUT/'responses'/(sid+'.json');request_path=OUT/'requests'/(sid+'.json')
                if not response_path.exists():
                    prior=cached_response(sid,row['audio_sha256'])
                    if prior:
                        response,request=prior;body=json.loads(response.read_text());metadata=json.loads(request.read_text())
                        metadata.update(provenance='prior_experiment',source_response=str(response),source_response_sha256=r.sha(response))
                    else:
                        start=time.monotonic()
                        with Path(row['audio_path']).open('rb') as f:
                            resp=session.post('http://127.0.0.1:8002/v1/audio/transcriptions',files={'file':('audio.wav',f,'audio/wav')},data=DATA,timeout=(10,240))
                        resp.raise_for_status();body=resp.json();assert isinstance(body.get('text'),str)
                        metadata={'data':DATA,'audio_sha256':row['audio_sha256'],'elapsed_seconds':time.monotonic()-start,'updated_at':r.now(),'provenance':'new_request'}
                    # Request metadata precedes response, so interruption never leaves an unauditable cached response.
                    r.save(request_path,metadata);r.save(response_path,body)
                body=json.loads(response_path.read_text());metadata=json.loads(request_path.read_text())
                assert metadata['data']==DATA and metadata['audio_sha256']==row['audio_sha256']
                retry=clean(body['text']);duration=row['duration_seconds']
                result={'segment_id':sid,'recording_id':rid,'duration_seconds':duration,'start_seconds':row['start_seconds'],'end_seconds':row['end_seconds'],
                        'audio_path':row['audio_path'],'texts':policy_texts(row['transcript'],retry,duration),
                        'baseline_flag':flagged(row['transcript'],duration),'retry_flag':flagged(retry,duration),
                        'provenance':metadata['provenance'],'response_path':str(response_path)}
                r.save(OUT/'rows'/(sid+'.json'),result);outputs[sid]=result;done+=1
        progress('scoring',done,1182)
        summary,blocks=evaluate(meetings,outputs)
        progress('export_and_validation',done,1182)
        export(summary,blocks,outputs,meetings);finalize(summary,blocks,outputs,hashes)
        progress('complete',done,1182)
        print(json.dumps({'aggregates':summary['aggregates'],'baseline_flags':summary['baseline_flagged_segments'],'new_flags':summary['new_flagged_segments']},ensure_ascii=False),flush=True)
    except Exception as exc:
        progress('failed',done,1182,error=str(exc));traceback.print_exc();raise


if __name__=='__main__':main()
