"""Run only the frozen 40-request dev pilot, with one shared CNY 5 budget."""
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

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT/'evidence/translation/flores200_dev_pilot'
os.environ.update(TMPDIR='/data/lsr/tmp', XDG_CACHE_HOME='/data/lsr/.cache',
                  HF_HOME='/data/lsr/.cache/huggingface', PYTHONDONTWRITEBYTECODE='1')
sys.path.insert(0, str(ROOT/'DataFlow'))
sys.path.append('/data/lsr/tmp/translation_test_deps')
from budget_serving import BudgetServing, BudgetStop, save, digest
from dataflow.statics.pipelines.api_pipelines.translation_benchmark_pipeline import TranslationBenchmarkPipeline


def now(): return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def config():
    values = dict(os.environ)
    for line in (ROOT/'DataFlow/.env.core_speech_rag').read_text().splitlines():
        parts = shlex.split(line, comments=True)
        if parts and parts[0] == 'export': parts = parts[1:]
        if not parts: continue
        if len(parts) != 1 or '=' not in parts[0]: raise ValueError('Literal env assignments required')
        k, v = parts[0].split('=', 1); values[k] = v
    return values['DF_RAG_LLM_API_URL'], values[values.get('DF_RAG_LLM_KEY_ENV', 'DF_RAG_LLM_API_KEY')]


def export_review(evaluation_dir):
    rows = [json.loads(line) for line in (evaluation_dir/'translations.jsonl').read_text().splitlines()]
    headers = ['样本', '方向', '源文', '参考译文', '模型译文', '生成状态']
    content = ['<!doctype html><meta charset="utf-8"><title>FLORES-200 dev 小样本翻译</title>',
               '<style>body{font:16px sans-serif;margin:24px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:10px;vertical-align:top}td{max-width:400px;white-space:pre-wrap}</style>',
               '<h1>FLORES-200 dev：固定 20 对，中英双向</h1><p>仅为开发小样本；参考不是唯一合理表达。未进行人工质量验收。</p>',
               '<table><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr>']
    for r in rows:
        values = [r['sample_id'], r['direction'], r['source'], '\n'.join(r['references']),
                  r['translation'] or '', r['translation_details']['status']]
        content.append('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in values)+'</tr>')
    content.append('</table>')
    (OUT/'review.html').write_text('\n'.join(content), encoding='utf-8')


def run(prepare_only=False):
    plan = json.loads((OUT/'sample_manifest.json').read_text())
    rows = [json.loads(line) for line in (OUT/'input.jsonl').read_text().splitlines()]
    if (len(rows) != 40 or plan['selected_pairs'] != 20 or plan['devtest_used']
            or hashlib.sha256((OUT/'input.jsonl').read_bytes()).hexdigest() != plan['input_sha256']
            or any(r['split'] != 'development' for r in rows)):
        raise ValueError('Unexpected pilot scope')
    url, key = config()
    service = BudgetServing(url, key, OUT/'billing', defer_invoice=True)
    pricing = service._verify_pricing()
    if prepare_only:
        save(OUT/'status.json', dict(stage='prepared', updated_at=now(), requests=40,
                                    budget_cny=5, pricing=pricing, paid_requests=0))
        print('Prepared 20 pairs / 40 requests, budget CNY 5; no model call')
        return
    revision = 'gpt-5.6-sol-proxy-alias-flores-dev-v1-' + hashlib.sha256(
        Path(__file__).with_name('budget_serving.py').read_bytes()).hexdigest()
    save(OUT/'status.json', dict(stage='running', updated_at=now(), requests=40, budget_cny=5))
    try:
        # Preserve the original partial run and its exact frozen implementation.
        evaluation_dir = OUT/'evaluation_metered'
        summary = TranslationBenchmarkPipeline(service, OUT/'input.jsonl', evaluation_dir, revision, batch_size=1).run()
        export_review(evaluation_dir)
        ledger = json.loads((OUT/'billing/ledger.json').read_text())
        requests = ledger['requests']
        pending = sum(bool(r.get('invoice_pending')) for r in requests)
        cost = dict(confirmed_charged_usd=sum(r.get('billing', {}).get('quota_usd', 0) for r in requests),
                    confirmed_cny_at_display_rate=sum(r.get('estimated_display_cny', 0) for r in requests),
                    invoices_pending=pending,
                    conservative_cny=sum(r['charged_or_reserved_cny'] for r in requests),
                    budget_cny=5, calls=len(requests),
                    prompt_tokens=sum(r['prompt_tokens'] for r in requests),
                    completion_tokens=sum(r['completion_tokens'] for r in requests),
                    interpretation='Provider quota debit, including billed reasoning; CNY estimate at displayed conversion, not a payment receipt')
        save(OUT/'cost_summary.json', cost)
        save(OUT/'status.json', dict(stage='translations_complete_billing_pending' if pending else 'complete', updated_at=now(), requests=40,
                                    evaluation_dir=str(evaluation_dir),
                                    failures=sum(g['failed'] for g in summary['groups']), cost=cost))
        print(json.dumps(dict(groups=summary['groups'], cost=cost), ensure_ascii=False, indent=2))
    except Exception as exc:
        save(OUT/'status.json', dict(stage='stopped', updated_at=now(), error_type=type(exc).__name__,
                                    reason=str(exc) if isinstance(exc, BudgetStop) else 'See local code; provider bodies omitted'))
        print('Pilot stopped:', type(exc).__name__, str(exc) if isinstance(exc, BudgetStop) else '')
        raise SystemExit(1)
    finally:
        service.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.prepare_only)
