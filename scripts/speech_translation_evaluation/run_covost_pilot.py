"""Run the fixed 10-audio CoVoST2 dev pilot within the remaining CNY 5 budget."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT=Path('/data/lsr/dataflow');OUT=ROOT/'evidence/translation/covost2_dev_pilot'
sys.path.insert(0,str(ROOT/'DataFlow'))
sys.path.insert(0,str(ROOT/'scripts/translation_evaluation'))
sys.path.append('/data/lsr/tmp/translation_test_deps')
sys.path.insert(0,'/data/lsr/local_services')
from runtime_env import environment
os.environ.update(environment());os.environ['PATH']='/data/lsr/envs/dataflow/bin:'+os.environ['PATH']
from run_flores_pilot import config
from pilot_budget_serving import BudgetServing,BudgetStop
from dataflow.statics.pipelines.api_pipelines.speech_translation_benchmark_pipeline import SpeechTranslationBenchmarkPipeline
from dataflow.example.CoreSpeech.delivery.pipeline import SpeechDeliveryPipeline as SpeechProcessingPipeline

from dataflow.utils.speech.stage_support import save
from dataflow.utils.speech.benchmark import digest,file_hash
from dataflow.serving.qwen_asr_serving import QwenASRServing
from dataflow.serving.qwen_forced_aligner_serving import QwenForcedAlignerServing
from dataflow.serving.atst_sed_serving import ATSTSEDServing


def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_text())


class Speech(SpeechProcessingPipeline):


    def __init__(self, *args, **kwargs):
        kwargs["enable_short_audio_transport"] = True
        super().__init__(*args, **kwargs)


def speech_factory_config(services):
    sed_hashes={str(p):file_hash(p) for p in [Path('/data/lsr/atst-sed-service/server.py'),Path('/data/lsr/models/atst-f/ATST-F_strong_1.pt')]}
    return dict(asr_revision=digest(services['models']['asr']),aligner_revision=digest(services['models']['aligner']),
        sed_revision=digest(sed_hashes),sed_hashes=sed_hashes)


def settle(service):
    # One read-only billing query; never retry translation to obtain an invoice.
    with (OUT/'billing/budget.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ledger=read(OUT/'billing/ledger.json')
        try:
            logs=service._get('/api/log/token',True)
            if logs.get('success') is not True:raise BudgetStop('Billing query not successful')
            for row in ledger['requests']:
                if not row.get('invoice_pending'):continue
                matches=[r for r in logs.get('data',[]) if r.get('request_id') in row.get('request_ids',[]) and r.get('type')==2 and r.get('model_name')==service.model_name]
                if len(matches)!=1:continue
                bill=matches[0];quota=bill.get('quota')
                if isinstance(quota,bool) or not isinstance(quota,int) or quota<0:raise BudgetStop('Invalid billed quota')
                amount=quota/500000*8
                if amount>row['charged_or_reserved_cny']+1e-9:raise BudgetStop('Invoice exceeded reserved upper bound')
                row.update(invoice_pending=False,charged_or_reserved_cny=amount,
                    billing={**{k:bill.get(k) for k in ['request_id','group','quota','prompt_tokens','completion_tokens']},'quota_usd':quota/500000},
                    estimated_display_cny=quota/500000*row['pricing']['displayed_cny_per_usd'],settlement='matched provider invoice')
            save(OUT/'billing/ledger.json',ledger)
        except BudgetStop:
            # Retain the conservative, already reserved amount; do not claim an invoice.
            pass
    return ledger


def publish(summary,cost,stage):
    a='<!-- covost-speech-translation-pilot -->';b='<!-- /covost-speech-translation-pilot -->'
    text=f'''{a}
## CoVoST2双向语音翻译端到端小样本

更新：{now()}；状态`{stage}`。固定开发样本中译英5条、英译中5条，总音频60.6秒；镜像固定版本、两个validation首分片按文件名哈希取样，不代表完整dev/test。入选音频严格解码；源文件名、dev切分及目标译文逐条与官方TSV一致；镜像英文分片另1条未入选译文引号差异保留记录，未按质量换样本。

流程：SED必开→现有单句ASR/条件重试/双路对齐→实际ASR文本→gpt-5.6-sol翻译。主路不把参考送翻译模型，参考转写→翻译仅为独立诊断。空ASR不补参考，空译文保留计分。BLEU/chrF为SacreBLEU匹配指标，不是准确率或CER门槛；机器结果尚未经人工语义验收。
'''
    if summary:
        text+='\n| 方向 | 样本 | 端到端BLEU / chrF | 参考转写诊断BLEU / chrF |\n|---|---:|---:|---:|\n'
        diag={g['direction']:g for g in summary['reference_transcript_diagnostic']['groups']}
        for g in summary['end_to_end']['groups']:
            d=diag[g['direction']];text+=f"| {g['direction']} | {g['total']} | {g['bleu']:.4f} / {g['chrf']:.4f} | {d['bleu']:.4f} / {d['chrf']:.4f} |\n"
    if cost:text+=f"\n本轮请求{cost['calls']}次，保守计费上界/核销合计{cost['conservative_cny']:.6f}元，待核销{cost['invoices_pending']}次；此前FLORES保守费用{cost['previous_flores_conservative_cny']:.6f}元，累计保守值{cost['combined_conservative_cny']:.6f}元≤5元。\n"
    text+='\n[复核及逐条译文](../evidence/translation/covost2_dev_pilot/evaluation/review.html) · [状态](../evidence/translation/covost2_dev_pilot/status.json) · [费用](../evidence/translation/covost2_dev_pilot/cost_summary.json) · [来源与抽样](../evidence/translation/covost2_dev_pilot/sample_manifest.json)。\n'+b+'\n'
    with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);p=ROOT/'data_registry/CAPACITY.md';old=p.read_text()
        new=old[:old.index(a)]+text+old[old.index(b)+len(b):] if a in old else text+'\n'+old
        tmp=p.with_suffix('.covost.tmp');tmp.write_text(new);tmp.replace(p)


def run(prepare_only=False):
    plan=read(OUT/'sample_manifest.json');inputs=[json.loads(s) for s in (OUT/'input.jsonl').read_text().splitlines()]
    assert plan['records']==len(inputs)==10 and not plan['test_used']
    assert file_hash(OUT/'input.jsonl')==plan['input_sha256']
    assert all(r['official_split']=='dev' and file_hash(r['speech']['audio_path'])==r['source_audio_sha256'] for r in inputs)
    prior=read(ROOT/'evidence/translation/flores200_dev_pilot/cost_summary.json')['conservative_cny']
    assert prior+4<=5
    url,key=config();service=BudgetServing(url,key,OUT/'billing',defer_invoice=True,budget_cny=4,max_requests=20)
    clients=[]
    try:
        pricing=service._verify_pricing()
        if prepare_only:
            save(OUT/'pricing_preflight.json',dict(updated_at=now(),pricing=pricing,new_budget_cny=4,
                previous_flores_conservative_cny=prior,total_authorized_cny=5,paid_calls=0));return
        services=read(ROOT/'evidence/capacity/duplexconv_bulk/services.json');revisions=speech_factory_config(services)
        def factory(language,path,out):
            lane=services['lanes'][0 if language=='zh' else 1]
            a=QwenASRServing(lane['asr_url'],services['models']['asr']['model_path'],language=language,read_timeout=240)
            retry=QwenASRServing(lane['asr_url'],services['models']['asr']['model_path'],language=language,repetition_penalty=1.1,read_timeout=240)
            align=QwenForcedAlignerServing(lane['aligner_url'],read_timeout=240)
            sed=ATSTSEDServing('http://127.0.0.1:8015/v1/audio/events',read_timeout=240)
            for c in [a,retry,align,sed]:c.session.trust_env=False;clients.append(c)
            return Speech(a,align,str(path),str(out),revisions['asr_revision'],revisions['aligner_revision'],
                retry_serving=retry,sed_serving=sed,sed_revision=revisions['sed_revision'])
        revision=digest(dict(revisions=revisions,services=services,runner_sha256=file_hash(__file__)))
        translation_revision='gpt-5.6-sol-proxy-covost-dev-'+file_hash(Path(__file__).with_name('pilot_budget_serving.py'))
        protocol=dict(speech_revision=revision,translation_revision=translation_revision,
            input_sha256=plan['input_sha256'],new_budget_cny=4,total_budget_cny=5,previous_flores_conservative_cny=prior,
            max_paid_requests=20,model='gpt-5.6-sol',decoding=service.configs,
            paid_retry=False,asr_model=services['models']['asr']['model_path'],sed_required=True,
            reference_diagnostic=True,main_source='actual ASR transcript only')
        if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
        else:save(OUT/'protocol.json',protocol)
        save(OUT/'status.json',dict(stage='running',updated_at=now(),records=10));publish(None,None,'running')
        pipeline=SpeechTranslationBenchmarkPipeline(factory,service,OUT/'input.jsonl',OUT/'evaluation',revision,translation_revision,True)
        summary=pipeline.run()
        ledger=settle(service);requests=ledger['requests']
        cost=dict(calls=len(requests),paid_retries=0,budget_cny=4,
            conservative_cny=sum(r['charged_or_reserved_cny'] for r in requests),
            confirmed_quota_units=sum(r.get('billing',{}).get('quota_usd',0) for r in requests),
            confirmed_cny_at_display_rate=sum(r.get('estimated_display_cny',0) for r in requests),
            invoices_pending=sum(bool(r.get('invoice_pending')) for r in requests),
            prompt_tokens=sum(r.get('prompt_tokens',0) for r in requests),completion_tokens=sum(r.get('completion_tokens',0) for r in requests),
            previous_flores_conservative_cny=prior)
        cost['combined_conservative_cny']=prior+cost['conservative_cny'];assert cost['conservative_cny']<=4 and cost['combined_conservative_cny']<=5
        save(OUT/'cost_summary.json',cost)
        # Verify each saved translation came from the actual request, and independently rescore corpus metrics.
        from dataflow.operators.translation import TranslationQualityEvaluator,TranslationGenerator
        results=[json.loads(s) for s in (OUT/'evaluation/translations.jsonl').read_text().splitlines()]
        byhash={r['request_sha256']:r for r in requests};routes={'end_to_end':[],'reference_transcript_diagnostic':[]}
        assert len(results)==10 and len({r['sample_id'] for r in results})==10
        for original,r in zip(inputs,results):
            assert all(r[k]==v for k,v in original.items())
            for name,source,translated in [('end_to_end',r['asr_transcript'],r),('reference_transcript_diagnostic',r['asr_reference'],r['reference_transcript_diagnostic'])]:
                if source.strip():
                    prompt=TranslationGenerator(service,r['direction'],'unused').system_prompt
                    payload=dict(model=service.model_name,messages=[dict(role='system',content=prompt),dict(role='user',content=json.dumps({'source':source},ensure_ascii=False))],**service.configs)
                    row=byhash[digest(payload)];cache=read(OUT/'billing'/(row['request_sha256']+'.json'))
                    assert digest(cache)==row['response_sha256'] and cache['finish_reason']=='stop'
                    assert json.loads(cache['content'])['translation']==translated['translation']
                routes[name].append(dict(sample_id=r['sample_id'],dataset=r['dataset'],split=r['split'],direction=r['direction'],source=source,
                    references=r['translation_references'],translation=translated['translation'],translation_details=translated['translation_details']))
        for name,rs in routes.items():assert TranslationQualityEvaluator().evaluate(rs,allow_empty_source=True)['groups']==summary[name]['groups']
        save(OUT/'verification.json',dict(status='passed',records=10,all_inputs_and_references_preserved=True,
            paid_request_response_match=True,reference_isolation_checked=True,corpus_scores_recomputed=True,
            input_sha256=file_hash(OUT/'input.jsonl'),summary_sha256=file_hash(OUT/'evaluation/summary.json'),within_combined_budget=True,
            human_semantic_review=False))
        stage='complete' if not cost['invoices_pending'] else 'translations_complete_billing_pending'
        save(OUT/'status.json',dict(stage=stage,updated_at=now(),records=10,cost=cost));publish(summary,cost,stage)
        print(json.dumps(dict(stage=stage,groups=summary['end_to_end']['groups'],cost=cost),ensure_ascii=False,indent=2))
    except Exception as exc:
        save(OUT/'status.json',dict(stage='stopped',updated_at=now(),error_type=type(exc).__name__,reason=str(exc) if isinstance(exc,BudgetStop) else 'See log; provider bodies omitted'))
        raise
    finally:
        for c in clients:c.cleanup()
        service.cleanup()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');args=p.parse_args()
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(args.prepare_only)
