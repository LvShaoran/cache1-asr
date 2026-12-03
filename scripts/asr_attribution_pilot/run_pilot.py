"""Six frozen existing ASR samples, four text-only requests, no speech reruns."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import shlex
import sys
from zoneinfo import ZoneInfo

ROOT=Path('/data/lsr/dataflow')
OUT=ROOT/'evidence/capacity/asr_attribution_text_pilot'
os.environ.update(TMPDIR='/data/lsr/tmp',XDG_CACHE_HOME='/data/lsr/.cache',PYTHONDONTWRITEBYTECODE='1')
sys.path.insert(0,str(ROOT/'DataFlow'))
from dataflow.asr_attribution import AttributionEngine,AttributionConfig,Sample
from dataflow.asr_attribution.normalization import normalize
from dataflow.asr_attribution.differences import extract
from dataflow.asr_attribution.judges import TextJudge
from metered_text import MeteredText,BudgetStop,save,digest

CONFIG=AttributionConfig(consistency_check='off',max_attempts=1)
TARGETS={'1000114_6c7e582a':'location_substitution','1000114_c67b976d':'character_insertion',
         '1000114_a66d11fa':'negation_deletion','1000066_738fa1d7':'homophone_pronoun'}
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def config():
    values=dict(os.environ)
    for line in (ROOT/'DataFlow/.env.core_speech_rag').read_text().splitlines():
        parts=shlex.split(line,comments=True)
        if parts and parts[0]=='export':parts=parts[1:]
        if not parts:continue
        if len(parts)!=1 or '=' not in parts[0]:raise ValueError('Literal env assignment required')
        k,v=parts[0].split('=',1);values[k]=v
    if values['DF_RAG_LLM_MODEL']!='gpt-5.6-sol':raise ValueError('Model changed from requested alias')
    return values['DF_RAG_LLM_API_URL'],values[values.get('DF_RAG_LLM_KEY_ENV','DF_RAG_LLM_API_KEY')]

def prepare():
    manifest=OUT/'sample_manifest.json'
    if manifest.exists():return json.loads(manifest.read_text())
    folder=ROOT/'evidence/capacity/kespeech_mirror_test/evaluation/batches/000/recordings'
    picked=[];controls=[]
    for path in sorted(folder.glob('*.json')):
        record=json.loads(path.read_text());segments=record['segments'];refs=record['references']
        if len(segments)!=1 or len(refs)!=1 or record['skipped_intervals']:continue
        segment,ref=segments[0],refs[0]
        if segment['start_sample']!=0 or ref['start_sample']!=0 or segment['end_sample']!=ref['end_sample']:continue
        if record['annotations']['sed']['status']!='valid':continue
        reference,hypothesis=ref['text'],segment['transcript']
        spans=extract(reference,hypothesis,normalize(reference,CONFIG),normalize(hypothesis,CONFIG),CONFIG)
        sid=record['recording_id']
        if sid not in TARGETS and (spans or len(controls)>=2):continue
        if sid in TARGETS and len(spans)!=1:raise ValueError('Expected one difference per selected sample')
        audio=Path(segment['audio_path'])
        sample=Sample('kespeech_'+sid,str(audio),reference,hypothesis,
                      metadata=dict(dataset='kespeech',language='zh',dialect=record['source_record']['dialect']),
                      processing_provenance=dict(source_record_path=str(path),source_record_sha256=sha(path),
                         source_audio_sha256=record['source_sha256'],asr_input_audio_sha256=sha(audio),
                         sed_status='valid',asr_reused=True,sed_reused=True,
                         source_range_samples=[segment['start_sample'],segment['end_sample']]))
        item=dict(sample=sample.to_dict(),category=TARGETS.get(sid,'normalization_only_control'),
                  expected_difference_count=len(spans))
        (picked if sid in TARGETS else controls).append(item)
    if len(picked)!=4 or len(controls)!=2:raise ValueError('Frozen six-sample scope unavailable')
    selected=picked+controls
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'input.jsonl').write_text(''.join(json.dumps(x['sample'],ensure_ascii=False)+'\n' for x in selected))
    protected={}
    for row in selected:
        s=row['sample'];p=s['processing_provenance']
        protected[p['source_record_path']]=p['source_record_sha256']
        protected[s['audio_path']]=p['asr_input_audio_sha256']
    plan=dict(created_at=now(),model='gpt-5.6-sol',samples=6,expected_text_calls=4,budget_cny=5,
              config=CONFIG.to_dict(),input_sha256=sha(OUT/'input.jsonl'),
              selection='Four predetermined diagnostic cases plus first two normalized-equal controls in batch 000, sorted by source filename',
              purpose='Integration pilot, not random sampling or benchmark accuracy',
              audio_uploads=0,new_asr_calls=0,new_sed_calls=0,
              cases=[dict(sample_id=x['sample']['sample_id'],category=x['category'],expected_difference_count=x['expected_difference_count']) for x in selected],
              protected_source_sha256=protected)
    save(manifest,plan);save(OUT/'status.json',dict(stage='prepared',updated_at=now(),samples=6,paid_requests=0))
    return plan

def summarize(engine,plan,service):
    folder=engine.export();records=[json.loads(p.read_text())['bundle'] for p in sorted((folder/'records').glob('*.json'))]
    for name in ('samples','differences.predicted','evidence'):
        save(folder/(name+'.pretty.json'),[json.loads(line) for line in (folder/(name+'.jsonl')).read_text().splitlines()])
    cases=[case for r in records for case in r['differences']]
    evidence=[e for r in records for e in r['evidence_records']]
    ledger=json.loads((OUT/'billing/ledger.json').read_text());requests=ledger['requests']
    unchanged=all(sha(p)==h for p,h in plan['protected_source_sha256'].items())
    if not unchanged:raise ValueError('Protected source changed')
    if any(c['evidence']['audio_support']!='NOT_EVALUATED' or c['accepted_audio_evidence'] for c in cases):
        raise ValueError('Text-only pilot produced audio evidence')
    if any(a['selected'] or a.get('reason')!='DISABLED' for r in records for a in r['audio_checks']):
        raise ValueError('Optional audio audit unexpectedly enabled')
    for row in requests:
        payload=json.loads((OUT/'billing'/(row['request_sha256']+'.request.json')).read_text())
        if any(not isinstance(m['content'],str) for m in payload['messages']):raise ValueError('Non-text model input')
        text=payload['messages'][1]['content']
        if any(x in text for x in ('audio_path','audio_time_range_sec','/data/lsr/')):raise ValueError('Audio metadata in text request')
    cost=dict(confirmed_cny=sum(r.get('charged_cny',0) for r in requests),
              upper_bound_cny=sum(r['charged_or_reserved_cny'] for r in requests),
              invoices_pending=sum(bool(r.get('invoice_pending',True)) for r in requests),
              budget_cny=5,paid_requests=len(requests),
              prompt_tokens=sum(r.get('prompt_tokens',0) for r in requests),
              completion_tokens=sum(r.get('completion_tokens',0) for r in requests))
    passed=(len(records)==6 and len(cases)==4 and len(evidence)==4 and all(e['status']=='SUCCESS' for e in evidence))
    result=dict(status='passed' if passed else 'needs_review',checked_at=now(),model='gpt-5.6-sol',
                samples=len(records),differences=len(cases),text_success=sum(e['status']=='SUCCESS' for e in evidence),
                processing_complete=sum(r['sample']['processing_status']=='COMPLETE' for r in records),
                text_failed=sum(e['status']=='FAILED' for e in evidence),normalized_equal_controls=sum(not r['differences'] for r in records),
                source_unchanged=unchanged,audio_uploads=0,new_asr_calls=0,new_sed_calls=0,
                all_audio_support_not_evaluated=True,all_audits_disabled=True,
                real_audio_accuracy_validated=False,human_gold_available=False,evaluation_dir=str(folder),cost=cost)
    save(OUT/'verification.json',result);save(OUT/'cost_summary.json',cost)
    table=[]
    for r in records:
        s=r['sample']
        for c in r['differences'] or [None]:
            values=[s['sample_id'],s['raw_input']['reference'],s['raw_input']['hypothesis'],
                    c['difference_relation']['semantic_relation'] if c else 'NONE_AFTER_NORMALIZATION',
                    json.dumps(c['content_attributes'],ensure_ascii=False) if c else '不调用LLM',
                    json.dumps(c['risk'],ensure_ascii=False) if c else '',
                    c['evidence']['audio_support'] if c else '未做音频审计']
            table.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+'</tr>')
    relative=lambda path:html.escape(os.path.relpath(path,OUT),quote=True)
    detailed=folder/'review.html'
    links=''.join('<li><a href="'+relative(p)+'">'+html.escape(label)+'</a></li>' for p,label in [
        (detailed,'详细复核页索引'),(folder/'review_0000.html','详细复核页（全部6条）'),
        (folder/'samples.pretty.json','样本详情（缩进版 samples.pretty.json）'),
        (folder/'differences.predicted.pretty.json','差异详情（缩进版 differences.predicted.pretty.json）'),
        (folder/'evidence.pretty.json','文本证据（缩进版 evidence.pretty.json）'),
        (folder/'samples.jsonl','samples.jsonl'),(folder/'differences.predicted.jsonl','differences.predicted.jsonl'),
        (folder/'evidence.jsonl','evidence.jsonl'),(folder/'audio_checks.predicted.jsonl','audio_checks.predicted.jsonl'),
        (folder/'normalization_log.jsonl','normalization_log.jsonl'),(folder/'review_queue.jsonl','review_queue.jsonl'),
        (folder/'manifest.json','manifest.json'),(folder/'summary.json','summary.json')])
    document='<!doctype html><meta charset="utf-8"><title>ASR文本分类小样本</title><style>body{font:15px sans-serif;margin:24px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px;vertical-align:top}td{white-space:pre-wrap}li{margin:5px 0}</style><h1>gpt-5.6-sol 文本差异分类：6条既有样本</h1><p>这是摘要页；4条差异＋2条归一化相同对照。仅验证文本分类链路；音频未发给模型，所有音频事实未评价。没有人工金标，格式成功率不等于准确率。</p><p>费用记录：'+html.escape(json.dumps(cost,ensure_ascii=False))+'</p><h2>详细结果与JSON文件</h2><ul>'+links+'</ul><table><tr>'+''.join('<th>'+x+'</th>' for x in ['样本','原参考','已有ASR输出','语义关系','内容属性','风险','音频支持'])+'</tr>'+''.join(table)+'</table>'
    (OUT/'review.html').write_text(document)
    save(OUT/'status.json',dict(stage='complete' if passed else 'needs_review',updated_at=now(),**result))
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=prepare()
        if sha(OUT/'input.jsonl')!=plan['input_sha256']:raise ValueError('Frozen input changed')
        if args.prepare_only:
            print(json.dumps(plan,ensure_ascii=False,indent=2));return
        for p,h in plan['protected_source_sha256'].items():
            if sha(p)!=h:raise ValueError('Protected source changed before run')
        endpoint,key=config();service=MeteredText(endpoint,key,OUT/'billing')
        judge=TextJudge(service,revision=digest(service.cache_identity),settings=service.configs)
        engine=AttributionEngine(OUT/'evaluation',text_judge=judge,config=CONFIG)
        save(OUT/'status.json',dict(stage='running',updated_at=now(),samples=6,max_text_requests=4))
        try:
            service.verify_pricing()
            for line in (OUT/'input.jsonl').read_text().splitlines():
                row=json.loads(line);result=engine.evaluate_sample(Sample(**row));engine.export()
                bundle=json.loads(Path(result['result_path']).read_text())['bundle']
                print(json.dumps(dict(sample_id=row['sample_id'],status=result['status'],differences=result['difference_count'],
                                     text_results=[e['status'] for e in bundle['evidence_records']]),ensure_ascii=False),flush=True)
                if any(e['status']=='FAILED' for e in bundle['evidence_records']):
                    raise BudgetStop('Text response failed validation; stopping without paid retry')
            try:service.reconcile()
            except BudgetStop as exc:print('Billing pending:',str(exc),flush=True)
            print(json.dumps(summarize(engine,plan,service),ensure_ascii=False,indent=2),flush=True)
        except Exception as exc:
            engine.export()
            save(OUT/'status.json',dict(stage='stopped',updated_at=now(),error_type=type(exc).__name__,
                                      reason=str(exc) if isinstance(exc,BudgetStop) else 'Inspect local code; provider bodies omitted'))
            print('Stopped:',type(exc).__name__,str(exc) if isinstance(exc,BudgetStop) else '',flush=True)
            raise SystemExit(1)
        finally:service.cleanup()

if __name__=='__main__':main()
