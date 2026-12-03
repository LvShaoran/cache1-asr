"""One-headset oracle-scope diagnostic; reuse ASR only for PCM-identical clips."""
import collections
import hashlib
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path

from english_pause import OUT as PARENT,SOURCE,RULES,metric,norm,trigger,r,pause_candidates,select_cuts

RID='EN2001a_EN2001a.Headset-0'
BASE=PARENT/'tracks/ami'/RID
OUT=PARENT/'ami_target_scope'
NAMES=['official','full_track_conditional','target_scope_conditional']
LABELS={'official':'原目标人官方切片','full_track_conditional':'整轨停顿＋条件重试','target_scope_conditional':'限制目标人标注范围＋停顿＋条件重试'}


def main():
    assert json.loads((PARENT/'status.json').read_text())['stage']=='paused_by_user'
    OUT.mkdir(parents=True,exist_ok=True)
    rowfile=BASE/'old_rows.json';recfile=SOURCE/'recordings/ami'/(RID+'.json')
    rows=sorted(json.loads(rowfile.read_text()),key=lambda x:(x['start_sample'],x['sample_id']))
    rec=json.loads(recfile.read_text())
    assert all(x['collection_role']=='development' and not x['redacted'] and x['speaker_id']=='MEE068' for x in rows)
    files=[rowfile,recfile,BASE/'comparison.jsonl',BASE/'summary.json',BASE/'segments.json',Path(rec['normalized_audio_path']),Path(__file__),Path(r.__file__),Path(__file__).with_name('english_pause.py'),Path(__file__).with_name('pause_segmentation.py')]
    files.extend(Path(x['normalized_audio_path']) for x in rows)
    hashes={str(p):r.sha(p) for p in files};assert hashes[rec['normalized_audio_path']]==rec['normalized_audio_sha256']
    regions=[]
    for row in rows:
        a,b=row['start_sample'],row['end_sample']
        if regions and a<=regions[-1][1]:regions[-1][1]=max(regions[-1][1],b)
        else:regions.append([a,b])
    wave,sr=r.sf.read(rec['normalized_audio_path'],dtype='float32');assert sr==16000
    originals=collections.defaultdict(list)
    for row in rows:originals[(row['start_sample'],row['end_sample'])].append(row)
    outputs=[]
    with r.sf.SoundFile(rec['normalized_audio_path']) as audio:
        for region_index,(a,b) in enumerate(regions):
            vad=[[max(v[0],a/16000)-a/16000,min(v[1],b/16000)-a/16000] for v in rec['vad_intervals_seconds'] if v[0]<b/16000 and v[1]>a/16000]
            candidates=pause_candidates(wave[a:b],vad);cuts,reasons=select_cuts(wave[a:b],candidates)
            for start,end in zip(cuts,cuts[1:]):
                start+=a;end+=a
                matches=originals[(start,end)]
                # This diagnostic observed exact equality for every clip. Never invent a transcript for changed audio.
                assert len(matches)==1,'Boundary changed: a new inference experiment would be needed'
                row=matches[0];ap=Path(row['normalized_audio_path']);assert hashes[str(ap)]==row['normalized_audio_sha256']
                audio.seek(start);actual=audio.read(end-start,dtype='int16');old,rate=r.sf.read(ap,dtype='int16')
                assert rate==16000 and r.np.array_equal(actual,old)
                flag=trigger(row['transcript'],(end-start)/16000)
                assert not flag,'Flag requires a separate authorized retry; no silent skip'
                outputs.append({'segment_id':f'{RID}_target_{len(outputs):04d}','region_index':region_index,'start_sample':start,'end_sample':end,'start_seconds':start/16000,'end_seconds':end/16000,
                                'audio_path':str(ap),'original_sample_id':row['sample_id'],'transcript':row['transcript'],'reference':row['reference_lexical'],
                                'reference_applicability':row['reference_applicability'],'start_reasons':reasons[start-a],
                                'provenance':'cached original ASR; exact boundaries, same recording and PCM verified','pcm_sha256':hashlib.sha256(actual.tobytes()).hexdigest(),'retry_triggered':flag})
    assert len(rows)==len(outputs)==len(regions)==136
    assert sum(x['end_sample']-x['start_sample'] for x in outputs)==sum(b-a for a,b in regions)
    by_original={x['original_sample_id']:x for x in outputs};comparison=[]
    totals={n:{m:{'errors':0,'reference_units':0} for m in ['wer','cer']} for n in NAMES}
    seen=[]
    for line in (BASE/'comparison.jsonl').read_text().splitlines():
        block=json.loads(line);ids=block['old_ids'];seen+=ids
        chosen=[by_original[sid] for sid in ids]
        assert all(block['start_seconds']<=x['start_seconds'] and x['end_seconds']<=block['end_seconds'] for x in chosen)
        hypotheses={'official':block['hypotheses']['official'],'full_track_conditional':block['hypotheses']['conditional'],
                    'target_scope_conditional':' '.join(x['transcript'] for x in chosen)}
        scores={n:metric(block['reference'],t) for n,t in hypotheses.items()}
        assert scores['official']==block['scores']['official']
        assert scores['full_track_conditional']==block['scores']['conditional']
        assert hypotheses['target_scope_conditional']==hypotheses['official']
        # Independent slow DP verification, using the same frozen text normalization/tokenization.
        ref=norm(block['reference'])
        for n,t in hypotheses.items():
            hyp=norm(t)
            for m,a,b in [('wer',ref.split(),hyp.split()),('cer',r.character_tokens(ref),r.character_tokens(hyp))]:
                assert r.edit_distance(a,b)==scores[n][m]['errors']
                for f in ['errors','reference_units']:totals[n][m][f]+=scores[n][m][f]
        for m in ['wer','cer']:assert len({scores[n][m]['reference_units'] for n in NAMES})==1
        comparison.append({'block_id':block['block_id'],'start_seconds':block['start_seconds'],'end_seconds':block['end_seconds'],'reference':block['reference'],'original_ids':ids,'hypotheses':hypotheses,'scores':scores})
    assert collections.Counter(seen)==collections.Counter(x['sample_id'] for x in rows)
    for v in totals.values():
        for m in v.values():m['rate']=m['errors']/m['reference_units'] if m['reference_units'] else None
    full_summary=json.loads((BASE/'summary.json').read_text())
    assert totals['full_track_conditional']==full_summary['metrics']['conditional']
    assert totals['official']==full_summary['metrics']['official']
    assert all(r.sha(p)==h for p,h in hashes.items())
    protocol={'created_at':r.now(),'recording_id':RID,'target_speaker':'MEE068','scope':'One headset only; parent batch remains paused',
              'time_regions':'Union of ALL original target-headset annotation intervals, including 13 event-only rows. No positive-gap merging, no padding, no concatenation across gaps. All 136 references retained.',
              'rules':RULES,'oracle_warning':'Official target-speaker times are ground-truth input to this diagnostic, not predicted diarization or deployment capability. Reference TEXT never selects cuts.',
              'cache_policy':'Reuse ASR only after exact interval and PCM equality; no new default inference or retries needed for this observed result.',
              'comparison':'Same original full-track experiment blocks/references, including empty-reference gaps. Target-scope method has empty output outside annotated target time; full-track original predictions remain intact.',
              'protected_hashes':hashes}
    r.save(OUT/'protocol.json',protocol);r.save(OUT/'segments.json',outputs)
    (OUT/'comparison.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in comparison))
    summary={'updated_at':r.now(),'status':'complete','recording_id':RID,'target_speaker':'MEE068','target_regions':len(regions),'new_segments':len(outputs),'exact_original_segments_reused':len(outputs),
             'changed_boundaries':0,'model_calls':0,'retry_trigger_count':0,'target_scope_seconds':sum(b-a for a,b in regions)/16000,'full_recording_seconds':rec['duration_seconds'],
             'reference_rows':len(rows),'reference_applicability_counts':dict(collections.Counter(x['reference_applicability'] for x in rows)),'common_blocks':len(comparison),'metrics':totals,
             'finding':'Scores return to original because all restricted intervals reproduce original clips and cached transcripts exactly. Supports input/reference scope mismatch as dominant driver for this headset; does not demonstrate added benefit from pause recutting, or resolution of overlap within target intervals.'}
    r.save(OUT/'summary.json',summary)
    validation={'updated_at':r.now(),'all136_original_refs_counted_once':True,'all136_cached_audio_pcm_verified':True,'new_scope_exactly_equals_annotation_union':True,'all_three_denominators_equal':True,'independent_dp_counts_match':True,
                'same_prior_fulltrack_blocks':True,'all_source_hashes_unchanged':len(hashes),'bulk_task_still_paused':json.loads((PARENT/'status.json').read_text())['stage']=='paused_by_user','new_model_calls':0,'oracle_timestamps_disclosed':True}
    H=html.escape
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>AMI目标时间范围诊断</title><style>body{font:16px system-ui;max-width:1100px;margin:30px auto;line-height:1.7}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px}details{border:1px solid #ddd;padding:10px;margin:10px}pre{white-space:pre-wrap}</style><h1>EN2001a / Headset-0：目标人范围诊断</h1>',
          '<p>使用官方目标人的标注时间范围（含纯事件区间），在范围内部应用同一可靠停顿规则。得到136段，与旧切片全部同边界、同PCM，故复用136条ASR，无新模型调用、无重试触发。三方案仍在原整轨共同块计分，参考与分母一致。官方时间属于诊断用真值，不能当作模型自动定位目标人的能力。批量实验继续暂停。</p>',
          '<table><tr><th>方案</th><th>WER</th><th>CER</th></tr>']
    for n in NAMES:page.append('<tr><td>'+LABELS[n]+'</td>'+''.join(f'<td>{totals[n][m]["rate"]:.4%}（{totals[n][m]["errors"]}/{totals[n][m]["reference_units"]}）</td>' for m in ['wer','cer'])+'</tr>')
    page+=['</table>',f'<p>音轨{rec["duration_seconds"]:.3f}秒 → 目标标注范围{summary["target_scope_seconds"]:.3f}秒；参考136行全部保留。分数恢复来自范围恢复，不是新切点带来的额外收益；目标人说话期间的其他人插话仍可能保留。</p>',
           '<p><a href="summary.json">统计</a> · <a href="protocol.json">协议</a> · <a href="validation.json">核验</a> · <a href="../ami_diagnosis.html">整轨串音诊断</a></p>']
    for x in outputs:
        url=os.path.relpath(x['audio_path'],OUT)
        page.append(f'<details><summary>{H(x["original_sample_id"])} {x["start_seconds"]:.3f}–{x["end_seconds"]:.3f}s</summary><audio controls preload="none" src="{H(url)}"></audio><p>参考：{H(x["reference"])}</p><p>原ASR／目标范围ASR：{H(x["transcript"])}</p></details>')
    (OUT/'review.html').write_text('\n'.join(page)+'</html>')
    r.save(OUT/'validation.json',validation)
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in {'href','src'}:assert (OUT/v.split('#')[0]).resolve().is_file()
    Links().feed((OUT/'review.html').read_text());validation['review_links_valid']=True;r.save(OUT/'validation.json',validation)
    marker='<!-- ami-target-scope -->';end='<!-- /ami-target-scope -->'
    lines=[marker,'### AMI单耳麦：限制目标人标注范围的诊断',f'更新：{r.now()}。仅EN2001a / Headset-0 / MEE068；用户授权单轨诊断，AMI/ICSI批量仍暂停。',
       f'将识别范围限制为该耳麦全部原标注区间并集（123个词汇区间＋13个纯事件区间），不扩边、不跨空隙拼接。整轨{rec["duration_seconds"]:.3f}秒中仅{summary["target_scope_seconds"]:.3f}秒进入诊断。范围内应用原VAD/能量可靠停顿规则，结果136段与原官方切片边界全部相同，无新切点。逐段验证PCM相同后复用136条既有ASR；无异常触发，模型调用0次。所有136条参考保留。',
       '| 同原整轨共同块/同参考 | WER | CER |','|---|---:|---:|']
    for n in NAMES:lines.append('| '+LABELS[n]+' | '+' | '.join(f'{totals[n][m]["rate"]:.4%}（{totals[n][m]["errors"]}/{totals[n][m]["reference_units"]}）' for m in ['wer','cer'])+' |')
    lines+=['结论：这条耳麦的暴涨主要来自识别范围与目标人参考范围不匹配；范围恢复后分数恰好回到原切片水平，因为音频与转写都相同。这是对既有结果的严格同范围复用与计分验证，不能说是新模型试跑，也不能宣称可靠停顿在本轨额外改善。使用官方时间属于oracle诊断；实际流程若没有这些时间，还需目标说话人活动定位。限制目标范围仍不会移除目标人发言期间的他人声音，不能视为语音分离。',
            '[目标范围试听](../evidence/capacity/english_pause_validation/ami_target_scope/review.html) · [统计](../evidence/capacity/english_pause_validation/ami_target_scope/summary.json) · [核验](../evidence/capacity/english_pause_validation/ami_target_scope/validation.json)。136音频PCM、参考唯一覆盖、三方案分母、独立DP编辑距离、保护文件哈希和链接核验通过。未恢复批量任务、未改正式pipeline、未修改原证据。',end]
    doc=r.ROOT/'data_registry/CAPACITY.md';text=doc.read_text();block='\n\n'.join(lines[:4])+'\n\n'+'\n'.join(lines[4:])
    if marker in text:text=text[:text.index(marker)]+block+text[text.index(end)+len(end):]
    else:text=text.replace('<!-- /english-pause-validation -->',block+'\n\n<!-- /english-pause-validation -->',1)
    doc.write_text(text)
    context=r.ROOT/'RECOVERED_CONTEXT.md';text=context.read_text();marker='<!-- ami-target-scope-current -->';end='<!-- /ami-target-scope-current -->'
    note=f'''{marker}
更新：{r.now()}。用户授权EN2001a Headset0单轨目标范围诊断，批量仍暂停。官方123词汇＋13事件范围并集259.115秒，可靠停顿规则产生136段全部与旧切片边界相同；PCM逐段验证后复用原ASR，0新调用，0重试。与整轨方案同共同块：旧/范围限制WER188/806=23.3251%、CER471/3129=15.0527%；整轨条件WER10178/806=1262.7792%、CER41638/3129=1330.7127%。严格证实范围恢复回到原成绩，不是新切分或新ASR改善；依赖官方目标时间为oracle诊断，未实现自动目标人定位/语音分离。证据evidence/capacity/english_pause_validation/ami_target_scope/含协议/136段/比较/统计/验证/试听；CAPACITY已记录。
{end}'''
    if marker in text:text=text[:text.index(marker)]+note+text[text.index(end)+len(end):]
    else:text=text.replace('<!-- /english-pause-current -->',note+'\n<!-- /english-pause-current -->',1)
    context.write_text(text)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
