"""AISHELL-1 saved-transcript reassessment. No ASR, audio, or alignment requests.

Run with /data/lsr/envs/dataflow/bin/python -B; all work/cache paths stay in /data/lsr.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'evidence/capacity/aishell1_reassessment'
SOURCE = ROOT / 'evidence/capacity/processing/results.jsonl'
sys.path.insert(0, '/data/lsr/local_services')
from runtime_env import environment
os.environ.update(environment())
sys.path.insert(0, str(ROOT / 'DataFlow'))
from dataflow.utils.speech.error_rates import normalize_text, edit_distance, character_tokens
from dataflow.utils.speech.glyphs import glyph_normalization_protocol, normalize_glyph_text
from dataflow.utils.speech.expressions import normalize_expression_text, expression_normalization_protocol
from dataflow.operators.core_speech.eval.transcript_style_evaluator import TranscriptStyleEvaluator
import jieba
import requests

MODEL = 'gpt-5.6-sol'
BATCH_SIZE = 8
WORKERS = 4
JIEBA = jieba.Tokenizer()
JIEBA.tmp_dir = '/data/lsr/.cache'
JIEBA.cache_file = 'jieba_aishell1.cache'
STAGES = ('baseline', 'numbers_original_spacing', 'glyphs',
          'numbers_glyphs_original_spacing', 'numbers_glyphs_consistent_spacing', 'expressions')
BATCH_PROMPT = TranscriptStyleEvaluator.DEFAULT_SYSTEM_PROMPT + '''
Batch transport: the user supplies {"items":[{"id":"...","reference":"...","prediction":"..."}, ...]}.
Judge each pair independently; do not use another pair as context. Return {"items":[...]} with exactly one result per supplied id.
Each item contains "id" plus all eight fields specified above (score,label,omissions,additions,contradictions,evidence,difference_types,requires_verification).
Every id must be returned exactly once. Do not add any other top-level keys.'''


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.' + path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temp.replace(path)


def write_rows(path, rows):
    temp = path.with_name('.' + path.name + '.tmp')
    with temp.open('w') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def read_rows(path):
    with path.open() as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield number, json.loads(line)
            except (ValueError, UnicodeError):
                raise ValueError(f'JSON parsing failed: {path}:{number}; original preserved') from None


def metric(a, b):
    # WER's common-tokenizer view removes the dataset's annotation word spaces
    # on BOTH sides. This is explicitly a new diagnostic, not official AISHELL WER.
    pairs = {'cer': (character_tokens(a), character_tokens(b)),
             'wer_whitespace': (a.split(), b.split()),
             'wer_jieba': (list(JIEBA.cut(''.join(a.split()), HMM=False)),
                           list(JIEBA.cut(''.join(b.split()), HMM=False)))}
    result = {}
    for name, (ref, hyp) in pairs.items():
        errors = edit_distance(ref, hyp)
        result[name] = dict(errors=errors, reference_units=len(ref),
                            rate=errors / len(ref) if ref else None)
    return result


def views(text):
    def norm(value, numbers, glyphs):
        return normalize_text(value, normalize_numbers=numbers, normalize_glyphs=glyphs, language='zh')
    # AISHELL source word spaces are annotation boundaries; removing them
    # before Chinese number parsing prevents asymmetric idiom/context matching.
    compact = re.sub(r'\s+', '', text)
    expression = normalize_expression_text(normalize_glyph_text(compact, 'zh', normalize_punctuation=False), 'zh')
    return dict(baseline=norm(text, False, False),
                numbers_original_spacing=norm(text, True, False),
                glyphs=norm(text, False, True),
                numbers_glyphs_original_spacing=norm(text, True, True),
                numbers_glyphs_consistent_spacing=norm(compact, True, True),
                expressions=norm(expression, True, True))


def compare(reference, prediction):
    a, b = views(reference), views(prediction)
    return {stage: metric(a[stage], b[stage]) for stage in STAGES}


def route(metrics):
    # Chinese routing uses CER, not the mismatched source-space WER.
    if metrics['baseline']['cer']['rate'] == 0:
        return 'baseline_equal'
    if metrics['numbers_glyphs_consistent_spacing']['cer']['rate'] == 0:
        return 'normalized_equal'
    if metrics['expressions']['cer']['rate'] == 0:
        return 'expression_equal'
    return 'semantic_pending'


def config():
    values = dict(os.environ)
    for line in (ROOT / 'DataFlow/.env.core_speech_rag').read_text().splitlines():
        parts = shlex.split(line, comments=True)
        if parts and parts[0] == 'export':
            parts = parts[1:]
        if not parts:
            continue
        if len(parts) != 1 or '=' not in parts[0]:
            raise ValueError('Expected literal env assignments; no shell evaluation')
        key, value = parts[0].split('=', 1)
        values[key] = value
    keyname = values.get('DF_RAG_LLM_KEY_ENV', 'DF_RAG_LLM_API_KEY')
    if not values.get(keyname) or not values.get('DF_RAG_LLM_API_URL'):
        raise RuntimeError('Judge endpoint/credential not configured')
    return values['DF_RAG_LLM_API_URL'], values[keyname]


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'protocol.json').exists():
        verify_protocol()
        return
    code = [Path(__file__), ROOT / 'DataFlow/dataflow/utils/speech/error_rates.py',
            ROOT / 'DataFlow/dataflow/utils/speech/glyphs.py', ROOT / 'DataFlow/dataflow/utils/speech/expressions.py',
            ROOT / 'DataFlow/dataflow/operators/core_speech/eval/transcript_semantic_evaluator.py',
            ROOT / 'DataFlow/dataflow/operators/core_speech/eval/transcript_style_evaluator.py']
    protected = [SOURCE, SOURCE.parent / 'protocol.json', ROOT / 'data_registry/ASR_REVIEW.html',
                 ROOT / 'evidence/capacity/current/asr_review_sampling.json',
                 ROOT / 'data_registry/aishell1/pilot_20261030/manual_review_summary.json']
    baseline = {str(p): sha(p) for p in protected}
    rows = []
    seen = set()
    excluded = Counter()
    for number, row in read_rows(SOURCE):
        if row.get('dataset') != 'aishell1':
            continue
        role = str(row.get('collection_role', ''))
        if 'holdout' in role or 'sealed' in role:
            excluded[role] += 1
            continue
        sid = row['sample_id']
        if sid in seen:
            raise ValueError('duplicate AISHELL-1 id: ' + sid)
        seen.add(sid)
        ref, pred = row.get('reference_original'), row.get('transcript')
        valid = isinstance(ref, str) and bool(ref.strip()) and isinstance(pred, str) and row.get('asr_status') == 'success'
        source_metrics = compare(ref, pred) if valid else None
        human = row.get('reviewed_text')
        reviewed_metrics = compare(human, pred) if valid and isinstance(human, str) and human.strip() else None
        comparison = reviewed_metrics if reviewed_metrics is not None else source_metrics
        comparison_ref = human if reviewed_metrics is not None else ref
        route_value = route(comparison) if comparison else 'not_scorable'
        if route_value == 'semantic_pending' and not pred.strip():
            route_value = 'empty_prediction'
        rows.append(dict(dataset='aishell1', sample_id=sid, source_path=str(SOURCE), source_line=number,
            source_reference=ref, human_reference=human, transcript=pred,
            comparison_reference=comparison_ref, reference_kind='human_review' if reviewed_metrics is not None else 'source',
            source_metrics=source_metrics, reviewed_metrics=reviewed_metrics,
            stored_source_scores=row.get('source_scores'), route=route_value,
            retained_reference=comparison_ref, retained_reference_kind='human_review' if reviewed_metrics is not None else 'source',
            original_quality=row.get('asr_quality'), original_review_reasons=row.get('review_reasons'),
            audio_path=row.get('normalized_audio_path'),
            alignment_provenance='Existing source/ASR alignments remain in source_path; no alignment for rewritten text is claimed',
            prior_review_status={k: row.get(k) for k in ('transcript_review_status', 'audio_review_status', 'manual_review_status')},
            duration_seconds=row.get('duration_seconds')))
    if not rows:
        raise ValueError('No AISHELL-1 saved results found')
    assert all(sha(Path(p)) == value for p, value in baseline.items()), 'Source changed during preparation'
    write_rows(OUT / 'input_results.jsonl', rows)
    protocol = dict(created_at=now(), dataset='aishell1', rows=len(rows), excluded_holdout=dict(excluded),
        protected_sha256=baseline, code_sha256={str(p): sha(p) for p in code},
        input_results_sha256=sha(OUT / 'input_results.jsonl'),
        judge_requested_model=MODEL, judge_prompt=BATCH_PROMPT, judge_temperature=0,
        batch_size=BATCH_SIZE, workers=WORKERS, max_completion_tokens=4096,
        tokenizer=dict(package='jieba', version=importlib.metadata.version('jieba'), HMM=False,
            dictionary_sha256=sha(Path(jieba.__file__).parent / 'dict.txt'),
            comparison='Remove annotation whitespace on both Chinese sides; common fixed tokenizer; diagnostic, not official word WER'),
        glyph=glyph_normalization_protocol('zh'), expressions=expression_normalization_protocol(),
        chinese_script='none', primary_metric='cer',
        routing='baseline CER=0 short-circuits; else symmetric number/glyph CER=0; else explicit-expression CER=0; else semantic',
        safety='No ASR/alignment calls. Text-only judge cannot establish audio truth. Semantic scores never replace WER/CER. Keep trusted human reference; otherwise retain source. No automatic qualification.',
        numeric_caveat='Internal numeric markers change CER denominators. Ungated original-spacing and consistent-spacing ablations are both retained, including regressions.',
        historical_call_reference='test_artifacts/core_speech_rag/asr_evaluation_20261025/run_evaluation.py')
    write(OUT / 'protocol.json', protocol)
    publish(rows, 'prepared')


def verify_protocol():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    if (importlib.metadata.version('jieba') != protocol['tokenizer']['version'] or
            sha(Path(jieba.__file__).parent / 'dict.txt') != protocol['tokenizer']['dictionary_sha256']):
        raise RuntimeError('Frozen tokenizer changed')
    for path, value in {**protocol['protected_sha256'], **protocol['code_sha256'],
                        str(OUT / 'input_results.jsonl'): protocol['input_results_sha256']}.items():
        if sha(Path(path)) != value:
            raise RuntimeError('Frozen protocol/input changed: ' + path)
    return protocol


def parse_batch(content, batch):
    parsed = TranscriptStyleEvaluator._json_object(content)
    if set(parsed) != {'items'} or not isinstance(parsed['items'], list):
        raise ValueError('invalid batch object')
    expected = {r['sample_id']: r for r in batch}
    result = {}
    for item in parsed['items']:
        if not isinstance(item, dict):
            raise ValueError('invalid batch item')
        item = dict(item)
        sid = item.pop('id', None)
        if not isinstance(sid, str) or sid not in expected or sid in result:
            raise ValueError('invalid/duplicate batch id')
        row = expected[sid]
        result[sid] = TranscriptStyleEvaluator._parse(json.dumps(item, ensure_ascii=False),
            row['comparison_reference'], row['transcript'])
    if set(result) != set(expected):
        raise ValueError('missing batch id')
    return result


def judge_batch(batch):
    url, key = config()
    items = [dict(id=r['sample_id'], reference=r['comparison_reference'], prediction=r['transcript']) for r in batch]
    identity = dict(endpoint_sha256=hashlib.sha256(url.encode()).hexdigest(), model=MODEL,
        temperature=0, system=BATCH_PROMPT, items=items, max_completion_tokens=4096)
    cache = OUT / 'judge_cache' / (digest(identity) + '.json')
    if cache.exists():
        response = json.loads(cache.read_text())
        if response['request'] != identity:
            raise ValueError('cache identity mismatch')
    else:
        payload = dict(model=MODEL, temperature=0, max_completion_tokens=4096,
            messages=[dict(role='system', content=BATCH_PROMPT),
                      dict(role='user', content=json.dumps({'items': items}, ensure_ascii=False))])
        started = time.monotonic()
        # Bound retries to transient service failures; never log response bodies,
        # headers or request exceptions containing URLs/credentials.
        for attempt in range(3):
            try:
                reply = requests.post(url, headers={'Authorization': 'Bearer ' + key}, json=payload, timeout=(15, 180))
            except requests.RequestException:
                if attempt == 2:
                    raise RuntimeError('Judge connection/timeout; credential and endpoint omitted') from None
                time.sleep(2 ** attempt)
                continue
            if reply.status_code == 200:
                break
            if reply.status_code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise RuntimeError('Judge HTTP ' + str(reply.status_code) + '; body omitted')
            time.sleep(2 ** attempt)
        data = reply.json()
        choice = data['choices'][0]
        response = dict(request=identity, content=choice['message'].get('content'),
            response_model=data.get('model'), response_id=data.get('id'), usage=data.get('usage'),
            finish_reason=choice.get('finish_reason'), elapsed_seconds=time.monotonic() - started, saved_at=now())
        write(cache, response)
    result = parse_batch(response['content'], batch)
    for sid, value in result.items():
        write(OUT / 'judgments' / (sid + '.json'), dict(sample_id=sid, judgment=value,
            request_cache=str(cache), response_model=response.get('response_model')))
    return result


def aggregate(rows, field):
    sums = {s: {m: Counter() for m in ('cer','wer_whitespace','wer_jieba')} for s in STAGES}
    count = 0
    for row in rows:
        if not row[field]:
            continue
        count += 1
        for stage, metrics in row[field].items():
            for name, score in metrics.items():
                sums[stage][name].update(errors=score['errors'], reference_units=score['reference_units'],
                                        nonzero_rows=int(score['errors'] > 0))
    return dict(rows=count, stages={s: {m: dict(c, micro_rate=c['errors']/c['reference_units'] if c['reference_units'] else None)
                                       for m,c in metrics.items()} for s,metrics in sums.items()})


def publish(rows, status, errors=None):
    results = []
    for row in rows:
        item = dict(row)
        path = OUT / 'judgments' / (row['sample_id'] + '.json')
        if row['route'] == 'semantic_pending' and path.exists():
            item['semantic'] = json.loads(path.read_text())
            item['route'] = 'semantic_complete'
        results.append(item)
    routes = Counter(r['route'] for r in results)
    semantics = [r['semantic']['judgment'] for r in results if 'semantic' in r]
    regression = Counter()
    for r in rows:
        if not r['source_metrics']:
            continue
        old_zero = r['source_metrics']['baseline']['cer']['rate'] == 0
        for stage in STAGES[1:]:
            score = r['source_metrics'][stage]['cer']['rate']
            if old_zero and score != 0:
                regression[stage + '_introduced_nonzero'] += 1
            elif not old_zero and score == 0:
                regression[stage + '_resolved_to_zero'] += 1
    summary = dict(updated_at=now(), dataset='aishell1', status=status, total=len(results), routes=dict(routes),
        source_comparison=aggregate(rows,'source_metrics'), human_comparison=aggregate(rows,'reviewed_metrics'),
        normalization_regressions=dict(regression), semantic_labels=dict(Counter(s['label'] for s in semantics)),
        semantic_difference_types=dict(Counter(t for s in semantics for t in s['difference_types'])),
        semantic_requires_verification=sum(s['requires_verification'] for s in semantics),
        semantic_mean_score=sum(s['score'] for s in semantics if s['score'] is not None)/sum(s['score'] is not None for s in semantics)
            if any(s['score'] is not None for s in semantics) else None,
        judge_requested_model=MODEL, errors=errors or [],
        asr_calls=0, alignment_calls=0, historical_results_overwritten=False, review_optional=True,
        note='Semantic labels are separate from edit-distance metrics; no normalization of prose or automatic reference replacement.')
    write_rows(OUT / 'results.jsonl', results)
    write_rows(OUT / 'optional_review.jsonl', [r for r in results if r['route'] in ('semantic_pending','empty_prediction','not_scorable')
        or r.get('semantic',{}).get('judgment',{}).get('requires_verification')])
    write(OUT / 'summary.json', summary)
    write(OUT / 'status.json', {k: summary[k] for k in ('updated_at','dataset','status','total','routes','errors')})
    update_capacity(summary)
    print(json.dumps(dict(status=status,total=len(results),routes=routes,semantic_labels=summary['semantic_labels']),ensure_ascii=False),flush=True)


def update_capacity(summary):
    path = ROOT / 'data_registry/CAPACITY.md'
    text = path.read_text()
    begin, end = '<!-- aishell1-reassessment -->', '<!-- /aishell1-reassessment -->'
    stages = summary['source_comparison']['stages']
    lines = [begin, '## AISHELL-1 已有转写分层复评', '',
        f"更新时间：{summary['updated_at']}。范围仅 AISHELL-1 已有 {summary['total']:,} 条开发结果，状态：**{summary['status']}**。复用原 ASR、VAD/信号及对齐证据；ASR/Aligner 调用均为 0。", '',
        '| 计分视图 | 原空格 WER | 同分词 WER（jieba） | CER | 非零 CER 条数 |',
        '|---|---:|---:|---:|---:|']
    labels = dict(baseline='字面基线（保留原去标点/小写设置）', numbers_original_spacing='数字规则（原空格，诊断）',
        glyphs='仅字形', numbers_glyphs_original_spacing='数字＋字形（原空格，诊断）',
        numbers_glyphs_consistent_spacing='数字＋字形（中文空格一致处理）',expressions='再加明确表达等价规则')
    def pct(v):
        return f'{v*100:.4f}%' if v is not None else '不适用'
    for stage in STAGES:
        values = stages[stage]
        lines.append(f"| {labels[stage]} | {pct(values['wer_whitespace']['micro_rate'])} | {pct(values['wer_jieba']['micro_rate'])} | {pct(values['cer']['micro_rate'])} | {values['cer']['nonzero_rows']:,} |")
    lines += ['', '**解释**：旧 WER 按参考分词空格与 ASR 无空格文本比较，存在分词口径不一致；同分词 WER 用固定 jieba 0.42.1 / HMM=False，两侧先移除中文标注空格，是新增诊断口径。数字内部标记会改变字符分母，各视图均报告计数；语义等价不把 WER/CER 改写为 0。', '',
        '流程：中文以基线 CER=0 短路；其余经数字/字形与明确表达规则，仍有差异才调用 `gpt-5.6-sol`。中文未加入自动口语改写；的地得、人名、填充词/重复等由语义评判分类并保留不确定性。既有人审修正优先作为比较参考，来源参考指标另算。', '',
        f"当前路由：`{json.dumps(summary['routes'],ensure_ascii=False)}`；语义结果：`{json.dumps(summary['semantic_labels'],ensure_ascii=False)}`；语义结果中建议自选复核 {summary['semantic_requires_verification']} 条。原始参考、人审、ASR、旧分数和 ASR_REVIEW.html 保留；没有按流畅度自动选择参考或增加合格小时。", '',
        '[逐条新分数](../evidence/capacity/aishell1_reassessment/results.jsonl) · [统计与规则回归](../evidence/capacity/aishell1_reassessment/summary.json) · [协议](../evidence/capacity/aishell1_reassessment/protocol.json) · [可选复核](../evidence/capacity/aishell1_reassessment/optional_review.jsonl)。', end, '']
    block = '\n'.join(lines)
    if begin in text:
        a = text.index(begin); b = text.index(end,a) + len(end)
        text = text[:a] + block.rstrip() + text[b:]
    else:
        anchor = '<!-- asr-listening-review -->'
        text = text.replace(anchor, block + '\n' + anchor, 1)
    text = re.sub(r'最后修改：[^\n]+', '最后修改：' + summary['updated_at'] + '（北京时间）。', text, count=1)
    tmp = path.with_name('.CAPACITY.md.reassessment.tmp')
    tmp.write_text(text); tmp.replace(path)


def run(limit=None):
    verify_protocol()
    rows = [r for _,r in read_rows(OUT / 'input_results.jsonl')]
    pending = [r for r in rows if r['route'] == 'semantic_pending']
    batches = [pending[i:i+BATCH_SIZE] for i in range(0,len(pending),BATCH_SIZE)]
    if limit is not None:
        batches = batches[:limit]
    batches = [b for b in batches if not all((OUT/'judgments'/(r['sample_id']+'.json')).exists() for r in b)]
    publish(rows, '语义评估处理中')
    errors = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(judge_batch,b): b for b in batches}
        for number,future in enumerate(as_completed(futures),1):
            try:
                future.result()
            except Exception as exc:
                # Persist ids/error class without credentials, URL or model body.
                errors.append(dict(sample_ids=[r['sample_id'] for r in futures[future]],error_type=type(exc).__name__))
                print('Judge batch failed: '+type(exc).__name__,flush=True)
                if len(errors)>=3:
                    for other in futures:
                        other.cancel()
                    break
            if number % 8 == 0 or number == len(futures):
                publish(rows, '语义评估处理中', errors)
    remaining = sum(r['route']=='semantic_pending' and not (OUT/'judgments'/(r['sample_id']+'.json')).exists() for r in rows)
    status = '完成' if remaining==0 else '试跑完成' if limit is not None and not errors else '部分完成，待接续'
    verify_protocol()
    publish(rows,status,errors)
    write(OUT/'preservation.json',dict(checked_at=now(),protected_files_unchanged=True,
        protected_sha256=json.loads((OUT/'protocol.json').read_text())['protected_sha256']))
    if errors:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare','smoke','run','background','refresh'])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == 'background':
        with (OUT/'worker.log').open('ab') as log:
            process = subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'run'],
                cwd=ROOT/'DataFlow',env=environment(),stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        write(OUT/'worker.json',dict(pid=process.pid,started_at=now(),detached=True,log=str(OUT/'worker.log')))
        print('Detached AISHELL-1 worker PID',process.pid)
        return
    with (OUT/'worker.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'prepare':
            prepare()
        elif args.action == 'refresh':
            verify_protocol()
            rows=[r for _,r in read_rows(OUT/'input_results.jsonl')]
            publish(rows,'已刷新')
        else:
            run(limit=2 if args.action == 'smoke' else None)


if __name__ == '__main__':
    main()
