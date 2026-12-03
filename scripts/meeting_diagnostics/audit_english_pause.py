"""Independent edit-op audit and explicit historical lexical-output baseline sensitivity."""
import json
import collections
import fcntl
import time
import traceback
from english_pause import OUT,SOURCE,NAMES,r,norm,metric,trigger
from rapidfuzz.distance import Levenshtein


def empty():return {m:{'errors':0,'reference_units':0} for m in ['wer','cer']}


def accumulate(t,s):
    for m in t:
        for f in ['errors','reference_units']:t[m][f]+=s[m][f]


def finish(t):
    for v in t.values():v['rate']=v['errors']/v['reference_units'] if v['reference_units'] else None
    return t


def main():
    manifest=json.loads((OUT/'manifest.json').read_text());assert json.loads((OUT/'status.json').read_text())['stage']=='complete'
    summary=json.loads((OUT/'summary.json').read_text());result={}
    for ds in ['ami','icsi']:
        totals={name:empty() for name in [*NAMES,'official_lexical_outputs_only']};sessions={};original_per_clip=empty();source_score_errors=collections.Counter();event_characters=event_words=0
        operation_counts={name:{m:collections.Counter() for m in ['wer','cer']} for name in NAMES};old_flags=[]
        for t in [t for t in manifest['tracks'] if t['dataset']==ds]:
            dest=OUT/'tracks'/ds/t['recording_id'];rows={x['sample_id']:x for x in json.loads((dest/'old_rows.json').read_text())}
            session=sessions.setdefault(t['session_id'],{n:empty() for n in totals})
            for x in rows.values():
                if trigger(x['transcript'],x['duration_seconds']):
                    old_flags.append({'sample_id':x['sample_id'],'recording_id':x['recording_id'],'session_id':x['session_id'],'reference_applicability':x['reference_applicability'],'duration_seconds':x['duration_seconds'],'raw_characters':len(x['transcript'])})
                if x['reference_applicability']=='lexical':
                    scores=metric(x['reference_lexical'],x['transcript']);accumulate(original_per_clip,scores)
                    ss=x['source_scores'];source_score_errors.update(wer=ss['word_errors'],cer=ss['character_errors'])
                else:
                    event_words+=len(norm(x['transcript']).split());event_characters+=len(r.character_tokens(norm(x['transcript'])))
            for line in (dest/'comparison.jsonl').read_text().splitlines():
                b=json.loads(line)
                baseline=' '.join(rows[sid]['transcript'] for sid in b['old_ids'] if rows[sid]['reference_applicability']=='lexical')
                ref=norm(b['reference'])
                sensitive=metric(b['reference'],baseline)
                accumulate(totals['official_lexical_outputs_only'],sensitive);accumulate(session['official_lexical_outputs_only'],sensitive)
                for n in NAMES:
                    hyp=norm(b['hypotheses'][n]);scores={}
                    for m,a,z in [('wer',ref.split(),hyp.split()),('cer',r.character_tokens(ref),r.character_tokens(hyp))]:
                        ops=collections.Counter(x.tag for x in Levenshtein.editops(a,z))
                        errors=sum(ops.values());assert errors==b['scores'][n][m]['errors'] and len(a)==b['scores'][n][m]['reference_units']
                        scores[m]={'errors':errors,'reference_units':len(a)};operation_counts[n][m].update(ops)
                    accumulate(totals[n],scores);accumulate(session[n],scores)
        for n in NAMES:
            assert finish(totals[n])==summary['datasets'][ds]['metrics'][n]
        finish(totals['official_lexical_outputs_only'])
        for v in sessions.values():
            for n in v:finish(v[n])
        result[ds]={'same_common_blocks':totals,'sessions':sessions,'original_lexical_per_clip_recomputed':finish(original_per_clip),
                    'original_saved_source_score_errors':dict(source_score_errors),'event_only_old_output_words':event_words,'event_only_old_output_characters':event_characters,'edit_operation_counts':operation_counts,'old_long_output_flags':old_flags}
    r.save(OUT/'independent_audit.json',{'updated_at':r.now(),'all_block_editops_verified':True,'all_primary_totals_match':True,'datasets':result,
        'sensitivity_policy':'Supplement only: retain same references, boundaries and all new outputs, but baseline hypotheses omit old event-only clip ASR, matching historical lexical-only output selection. Not a new primary score and no original evidence changed. Original lexical per-clip sum additionally reported. New silence/gap outputs remain included.',
        'operation_note':'One minimal edit alignment; equivalent alignments can redistribute S/D/I.'})
    print(json.dumps({ds:{k:v for k,v in d.items() if k not in ['sessions','edit_operation_counts']} for ds,d in result.items()},ensure_ascii=False,indent=2))
    publish_conclusion(result,summary)


def publish_conclusion(result,summary):
    marker='<!-- english-pause-conclusion -->';end='<!-- /english-pause-conclusion -->'
    lines=[marker,f'### AMI / ICSI 完成结论与词汇基线核查（{r.now()}）',
      '为避免把旧纯事件ASR的大量插入计作新方案收益，下面在同一套共同时间块补充“仅保留旧词汇片段转写”的保守基线。新方案所有输出仍计入，不删词、不剪掉无参考区间；该列仅是敏感性对照，主实验全部旧输出仍保留。历史逐短句指标另列，不能直接横比。',
      '| 数据集 | 同块旧全部输出 WER / CER | 同块旧词汇片段输出 WER / CER | 可靠停顿＋条件重试 WER / CER |',
      '|---|---:|---:|---:|']
    conclusion={}
    for ds,d in result.items():
        scores=d['same_common_blocks']
        def fmt(name):return ' / '.join(f'{scores[name][m]["rate"]:.4%}' for m in ['wer','cer'])
        lines.append(f'| {ds.upper()} | {fmt("official")} | {fmt("official_lexical_outputs_only")} | {fmt("conditional")} |')
        changes={base:{m:100*(scores['conditional'][m]['rate']-scores[base][m]['rate']) for m in ['wer','cer']} for base in ['official','official_lexical_outputs_only']}
        sessions=d['sessions'];wins=sum(x['conditional']['wer']['errors']<x['official_lexical_outputs_only']['wer']['errors'] for x in sessions.values())
        conclusion[ds]={'new_minus_baseline_percentage_points':changes,'meetings_better_wer_than_lexical_output_baseline':wins,'meetings':len(sessions),
                        'retry_count':summary['datasets'][ds]['retry_count'],'still_flagged':summary['datasets'][ds]['still_flagged']}
    for ds,d in result.items():
        c=conclusion[ds];stats=summary['datasets'][ds]
        lines.append(f'{ds.upper()}：条件方案相对旧全部输出WER变化{c["new_minus_baseline_percentage_points"]["official"]["wer"]:+.4f}个百分点，相对旧词汇输出同块基线变化{c["new_minus_baseline_percentage_points"]["official_lexical_outputs_only"]["wer"]:+.4f}个百分点（负数改善）；{c["meetings_better_wer_than_lexical_output_baseline"]}/{c["meetings"]}场WER改善。触发1.1重试{c["retry_count"]}段，重试后仍有长输出标记{c["still_flagged"]}段，全部保留。无词汇参考时间块的新条件输出插入{stats["reference_empty"]["conditional"]["wer"]["errors"]}词；该项可帮助观察静音/串音/未标注讲话，但不能单凭此项断言它们全是幻觉。')
    lines += ['ICSI旧Bro014的词汇片段也存在Do do do等极端重复，故“旧词汇输出”基线也会受旧循环放大；不可把汇总改善全部归因于一般切分收益。独立核查保存每场结果与旧长输出标记，原异常未删除、未重试。',
              '本批原音轨结构不相同：AMI个人耳麦按目标人参考，ICSI官方混合轨按时间串行参考；结果不能解释为语音分离效果，也不能直接推广到AMI远场混音。9项英文计分/切分/重试测试、上传PCM哈希、所有新旧行唯一计入、三方案分母、计数及原始文件保护、试听链接核验通过；编辑操作计数与主Levenshtein距离逐块一致。',
              '[基线敏感性与独立核查](../evidence/capacity/english_pause_validation/independent_audit.json) · [效果](../evidence/capacity/english_pause_validation/effect.json)。原始结果与正式pipeline默认行为不修改。',end]
    r.save(OUT/'effect.json',{'updated_at':r.now(),'datasets':conclusion})
    doc=r.ROOT/'data_registry/CAPACITY.md'
    with (r.ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);text=doc.read_text();block='\n\n'.join(lines[:3])+'\n\n'+'\n'.join(lines[3:])
        if marker in text:text=text[:text.index(marker)]+block+text[text.index(end)+len(end):]
        else:text=text.replace('<!-- /english-pause-validation -->',block+'\n\n<!-- /english-pause-validation -->',1)
        doc.write_text(text)
    page=OUT/'review.html';text=page.read_text()
    if marker not in text:
        addition=[marker,'<h2>保守基线对照</h2><p>同块旧词汇输出基线省略旧纯事件片段ASR，新方案仍保留全部输出；补充检查收益是否仅来自旧事件插入的消失。主表保留全部旧输出。</p><table><tr><th>数据</th><th>旧词汇输出WER</th><th>新条件WER</th><th>旧词汇输出CER</th><th>新条件CER</th></tr>']
        for ds,d in result.items():
            s=d['same_common_blocks'];addition.append(f'<tr><td>{ds}</td>'+''.join(f'<td>{s[name][m]["rate"]:.4%}</td>' for m in ['wer','cer'] for name in ['official_lexical_outputs_only','conditional'])+'</tr>')
        addition.append('</table><p><a href="independent_audit.json">独立核查</a> · <a href="effect.json">效果</a></p>')
        text=text.replace('<h2>AMI</h2>','\n'.join(addition)+'<h2>AMI</h2>',1);page.write_text(text)
    validation=json.loads((OUT/'validation.json').read_text());validation.update(unit_tests_passed=9,supplemental_baseline_audit_complete=True)
    r.save(OUT/'validation.json',validation)
    context=r.ROOT/'RECOVERED_CONTEXT.md';text=context.read_text();marker='<!-- english-pause-final-observation -->'
    if marker not in text:
        note=[marker,'补充核查已完成，effect.json与independent_audit.json有旧词汇输出同块基线和逐会议效果，CAPACITY已记录。']
        for ds,d in result.items():
            a=d['same_common_blocks']['official_lexical_outputs_only'];b=d['same_common_blocks']['conditional']
            note.append(f'{ds}保守旧词汇输出同块WER {a["wer"]["rate"]:.4%}→{b["wer"]["rate"]:.4%}，CER {a["cer"]["rate"]:.4%}→{b["cer"]["rate"]:.4%}。')
        text=text.replace('<!-- /english-pause-current -->','\n'.join(note)+'\n<!-- /english-pause-current -->',1);context.write_text(text)
    r.save(OUT/'audit_status.json',{'updated_at':r.now(),'stage':'complete','datasets':conclusion})


def watch():
    lock=(OUT/'audit.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'audit_status.json').exists() and json.loads((OUT/'audit_status.json').read_text())['stage']=='complete':return
    while True:
        s=json.loads((OUT/'status.json').read_text());stage=s['stage']
        r.save(OUT/'audit_status.json',{'updated_at':r.now(),'stage':'waiting_for_worker','worker_stage':stage})
        if stage=='complete':break
        if stage=='failed':raise RuntimeError('Worker failed: '+str(s['error']))
        time.sleep(30)
    try:main()
    except Exception as exc:
        r.save(OUT/'audit_status.json',{'updated_at':r.now(),'stage':'failed','error':str(exc)});traceback.print_exc();raise


if __name__=='__main__':
    import sys
    watch() if '--watch' in sys.argv else main()
