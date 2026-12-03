"""Read-only model audit and partial export; never makes network/model calls."""
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import sys

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT/'evidence/translation/covost2_dev_pilot'
sys.path.insert(0, str(ROOT/'DataFlow'))
from dataflow.operators.translation import TranslationGenerator


def read(p): return json.loads(p.read_text())
def digest(v): return hashlib.sha256(json.dumps(v, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
def save(p, v):
    tmp=p.with_suffix('.audit.tmp');tmp.write_text(json.dumps(v, ensure_ascii=False, indent=2)+'\n');tmp.replace(p)


def main():
    ledger=read(OUT/'billing/ledger.json');assert len(ledger['requests'])==1
    req=ledger['requests'][0]
    reply=read(OUT/'billing'/(req['request_sha256']+'.json'))
    assert digest(reply)==req['response_sha256'] and reply['finish_reason']=='stop'
    invoices=read(OUT/'billing/matched_invoice_audit.json')['matches'];assert len(invoices)==1
    bill=invoices[0];assert bill['request_id'] in req['request_ids']
    assert req['pricing']['currency_policy']=='official_cny_1to1'
    assert isinstance(bill['quota'], int) and bill['quota']>=0
    actual=bill['quota']/500000
    prior=read(ROOT/'evidence/translation/flores200_dev_pilot/cost_summary.json')['conservative_cny']
    # Preserve the failed-run reservation, alongside independently matched invoice.
    cost=dict(calls=1,paid_retries=0,confirmed_cny=actual,confirmed_quota=bill['quota'],
        currency_policy='official_cny_1to1',quota_per_unit=500000,
        previous_flores_conservative_cny=prior,combined_cny_with_prior_upper_bound=prior+actual,
        retained_reservation_cny=req['charged_or_reserved_cny'],
        combined_with_retained_reservation_cny=prior+req['charged_or_reserved_cny'],
        prompt_tokens_reported=req['prompt_tokens'],prompt_tokens_bound=req['prompt_tokens_bound'],
        further_paid_calls_blocked=True)
    assert cost['combined_with_retained_reservation_cny']<=5 and actual<=req['charged_or_reserved_cny']
    save(OUT/'cost_summary.json',cost)
    inputs=[json.loads(line) for line in (OUT/'input.jsonl').read_text().splitlines()]
    rows=[];matches=0;metrics={}
    for language in ['en','zh']:
        summary=read(OUT/'evaluation/speech'/language/'summary.json')
        group=summary['full_scope_diagnostic_groups'][f'covost2/{language}/provided_segments/development']
        metrics[language]={k:group['metrics']['selected/normalized/'+k] for k in ['cer','wer']}
    for r in inputs:
        rid=digest([r['dataset'],r['split'],r['direction'],r['sample_id']])
        speech=read(OUT/'evaluation/speech'/r['direction'].split('-')[0]/'recordings'/(digest([r['dataset'],rid])+'.json'))
        text=' '.join(s['transcript'] for s in speech['segments'])
        source,target=TranslationGenerator.LANGUAGES[r['direction']]
        payload=dict(model=ledger['policy']['model'], messages=[
            dict(role='system',content=TranslationGenerator.PROMPT.format(source=source,target=target)),
            dict(role='user',content=json.dumps({'source':text},ensure_ascii=False))],**ledger['policy']['configs'])
        translated=digest(payload)==req['request_sha256']
        matches+=translated
        rows.append(dict(r,asr_transcript=text,asr_reference=' '.join(x['text'] for x in speech['references']),
            translation=json.loads(reply['content'])['translation'] if translated else None,
            translation_status='returned_but_budget_violation' if translated else 'not_requested_budget_stop',
            skipped_intervals=speech['skipped_intervals'],asr_retries=sum(s['retry_triggered'] for s in speech['segments'])))
    assert matches==1 and len(rows)==10
    save(OUT/'partial_results.json',dict(records=rows,asr_metrics=metrics,translation_scores=None,
        note='One returned translation; incomplete corpus. No corpus BLEU/chrF reported.'))
    save(OUT/'verification.json',dict(status='partial_audit_passed',asr_records=10,translations_returned=1,
        translated_actual_asr_request_hash_verified=True,response_hash_verified=True,
        invoice_request_id_matched=True,within_budget=True,human_semantic_review=False,
        complete_translation_benchmark=False))
    save(OUT/'status.json',dict(stage='blocked_provider_token_bound',asr_completed=10,asr_total=10,
        translations_returned=1,translation_main_target=10,reference_diagnostic_completed=0,
        reason='Provider reported 22555 input tokens vs 917 request bound; no further paid requests',
        cost=cost,review='review.html'))
    h=html.escape
    page=['<!doctype html><meta charset="utf-8"><title>CoVoST2部分试跑复核</title>',
        '<style>body{max-width:1100px;margin:30px auto;font:16px/1.7 system-ui}pre{white-space:pre-wrap}audio{width:100%}td,th{padding:8px;border:1px solid #ccc}</style>',
        '<h1>CoVoST2双向语音翻译：部分试跑</h1>',
        '<p>10条SED / ASR / 对齐完成，1条英译中返回。代理报告的输入token超出预估，已停止付费；尚无双向BLEU/chrF结果。参考转写诊断未运行。</p>',
        f'<p>本轮账单：{actual:.5f}元。<a href="cost_summary.json">费用证据</a> · <a href="verification.json">核验</a></p>',
        '<table><tr><th>源语言</th><th>样本</th><th>ASR CER / WER</th></tr>']
    for lang,m in metrics.items():page.append(f'<tr><td>{lang}</td><td>5</td><td>{m["cer"]["rate"]*100:.4f}% / {m["wer"]["rate"]*100:.4f}%</td></tr>')
    page.append('</table><p>固定开发小样本，不代表完整测试集。SED保留全部音频；主译文只来自实际ASR，人工语义复核尚未进行。</p>')
    for r in rows:
        page.append('<details><summary>'+h(r['sample_id']+' · '+r['direction'])+'</summary>')
        page.append('<audio controls preload="none" src="'+h(os.path.relpath(r['speech']['audio_path'],OUT),quote=True)+'"></audio>')
        for label,text in [('原语言参考',r['asr_reference']),('实际ASR',r['asr_transcript']),('本轮译文',r['translation'] or '未调用：预算保护停止'),('官方目标译文参考','\n'.join(r['translation_references']))]:
            page.append('<p>'+label+'</p><pre>'+h(text)+'</pre>')
        page.append('</details>')
    (OUT/'review.html').write_text('\n'.join(page))
    a='<!-- covost-speech-translation-pilot -->';b='<!-- /covost-speech-translation-pilot -->'
    block=f'''{a}
## CoVoST2双向语音翻译实现与试跑

已实现 `SpeechTranslationBenchmarkPipeline`：SED必开→原ASR/条件重试/双路对齐→实际ASR文本翻译→BLEU/chrF；参考转写翻译为独立可选诊断，空ASR不补参考。代码接口与原文本翻译共17项测试、预算客户端20项测试通过。

固定中译英5条/英译中5条，共60.6秒，取自固定镜像首validation分片，官方TSV核对入选dev身份及目标译文；不代表完整dev/test。10条语音处理全部完成，SED排除0秒、重试0次。

| 源语言 | ASR完成 | 完整范围规则CER / WER | 语音翻译状态 |
|---|---:|---:|---|
| 中文 | 5/5 | 2.0619% / 1.9231% | 未调用 |
| 英文 | 5/5 | 1.1070% / 1.7857% | 1条译文返回后停止 |

**尚无完整双向BLEU/chrF。** 首个请求报告22555输入token，超过发送文本预估上界917；保护停止，无付费重试。已按request ID核实账单quota45360，当前平台 `official_cny_1to1` / 500000 quota单位折算为{actual:.5f}元；与此前FLORES保守费用累计{prior+actual:.6f}元。原请求预留仍保留，含历史的保守预留合计{prior+req['charged_or_reserved_cny']:.6f}元≤5元。额外输入开销成因未确认；进一步调用前需明确代理输入开销与可执行限额。未将局部输出记为完整质量验收。

[部分试听与译文](../evidence/translation/covost2_dev_pilot/review.html) · [状态](../evidence/translation/covost2_dev_pilot/status.json) · [费用](../evidence/translation/covost2_dev_pilot/cost_summary.json) · [来源清单](../evidence/translation/covost2_dev_pilot/sample_manifest.json) · [用法](../DataFlow/dataflow/example/CoreSpeech/SPEECH_TRANSLATION.md)。
{b}'''
    with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);p=ROOT/'data_registry/CAPACITY.md';old=p.read_text()
        assert a in old and b in old
        tmp=p.with_suffix('.covost.tmp');tmp.write_text(old[:old.index(a)]+block+old[old.index(b)+len(b):]);tmp.replace(p)
    print(json.dumps(dict(cost=cost,asr_records=len(rows),translations_returned=matches),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
