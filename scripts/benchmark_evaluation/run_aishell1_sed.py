"""Full AISHELL-1 test revalidation with mandatory SED and frozen current code."""
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import fcntl
import html
import json
import os
from pathlib import Path
import time
import wave

from run_official_aishell1 import ROOT, now, save, freeze
from run_official_librispeech import add
from dataflow.utils.speech.benchmark import digest, file_hash
from dataflow.utils.speech.sed_routing import POLICY
from dataflow.example.CoreSpeech.delivery.pipeline import SpeechDeliveryPipeline as SpeechProcessingPipeline

from dataflow.serving.qwen_asr_serving import QwenASRServing
from dataflow.serving.qwen_forced_aligner_serving import QwenForcedAlignerServing
from dataflow.serving.atst_sed_serving import ATSTSEDServing

SOURCE = ROOT / 'evidence/capacity/official_benchmarks/aishell1_test'
OUT = SOURCE / 'sed_evaluation'
KEY = 'aishell1/zh/provided_segments/test'


def read(path):
    return json.loads(Path(path).read_text())


class Speech(SpeechProcessingPipeline):


    def __init__(self, *args, **kwargs):
        kwargs["enable_short_audio_transport"] = True
        super().__init__(*args, **kwargs)
    pass


def state(stage, **kw):
    value = dict(stage=stage, updated_at=now(), pid=os.getpid(), **kw)
    save(OUT / 'status.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def prepare():
    state('verifying_inputs', total=7176)
    source = SOURCE / 'input.jsonl'
    old = read(SOURCE / 'evaluation/manifest.json')
    if file_hash(source) != old['input_sha256']:
        raise ValueError('Historical full test input changed')
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    expected = {r['recording_id']: r for r in read(SOURCE / 'acquisition_manifest.json')['records']}
    if len(rows) != 7176 or len(expected) != 7176 or {r['recording_id'] for r in rows} != set(expected):
        raise ValueError('Full official test coverage required')
    seconds = 0
    for row in rows:
        if row != expected[row['recording_id']] or row['strategy'] != 'provided_segments' or row['split'] != 'test':
            raise ValueError('Frozen source/reference mismatch')
        if file_hash(row['audio_path']) != row['source_audio_sha256']:
            raise ValueError('Source audio changed')
        with wave.open(row['audio_path'], 'rb') as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                raise ValueError('Unexpected source audio format')
            frames = wav.getnframes()
            if frames <= 0 or len(wav.readframes(frames)) != frames * 2:
                raise ValueError('Invalid/truncated audio')
            seconds += frames / 16000
    active = read('/data/lsr/local_services/active_asr_lanes.json')['lanes']
    lanes = [next(x for x in active if x['asr_url'] == f'http://127.0.0.1:{port}/v1/audio/transcriptions') for port in (8202, 8402)]
    models = read(SOURCE / 'model_revisions.json')
    for model in models.values():
        for name, sha in model['model_files'].items():
            if file_hash(Path(model['model_path']) / name) != sha:
                raise ValueError('Speech model checksum mismatch')
    paths = [Path(__file__), Path(__file__).with_name('run_official_aishell1.py'),
             Path(__file__).with_name('run_official_librispeech.py')]
    paths += sorted((ROOT / 'DataFlow/dataflow/statics/pipelines/api_pipelines').glob('core_speech*.py'))
    paths += sorted((ROOT / 'DataFlow/dataflow/utils/speech').glob('*.py'))
    paths += sorted((ROOT / 'DataFlow/dataflow/operators/core_speech').rglob('*.py'))
    paths += [ROOT / 'DataFlow/dataflow/serving' / name for name in (
        'qwen_asr_serving.py', 'api_asr_serving.py', 'qwen_forced_aligner_serving.py', 'atst_sed_serving.py')]
    sed_hashes = {str(p): file_hash(p) for p in (Path('/data/lsr/atst-sed-service/server.py'), Path('/data/lsr/models/atst-f/ATST-F_strong_1.pt'))}
    protocol = dict(version='aishell1-full-test-sed-1', total=7176, speakers=20,
        input_sha256=file_hash(source), source=str(source), audio_seconds=seconds,
        models=models, lanes=lanes, sed_hashes=sed_hashes, sed_revision=digest(sed_hashes),
        asr_revision=digest(models['asr']), aligner_revision=digest(models['aligner']),
        code_sha256={str(p): file_hash(p) for p in paths}, policy=POLICY,
        sed_required=True, strategy='provided_segments', language='zh', retry_penalty=1.1,
        batch_size=100, smoothing=False, diarization=False, paid_calls=0,
        full_scope='All 7176 references retained; SED-skipped audio emits no text and deletions count',
        scoring='Basic and numeric/glyph normalized micro CER/WER; Chinese WER uses jieba HMM=False',
        historical_asr_reused=False, tuning='No test-dependent parameter tuning')
    freeze(OUT / 'protocol.json', protocol)
    save(OUT / 'integrity.json', dict(samples=7176, speakers=len({r['speaker_id'] for r in rows}),
        input_sha256=file_hash(source), hours=seconds/3600, source_hashes_and_decode_verified=True,
        historical_reference_and_split_unchanged=True))
    return rows, protocol


def verify(folder, rows, tokenizer, protocol):
    from rapidfuzz.distance import Levenshtein
    from dataflow.utils.speech.error_rates import normalize_text, character_tokens
    total = {}; retries = skipped = changed_boundaries = 0
    expected_paths = {digest([r['dataset'], r['recording_id']])+'.json' for r in rows}
    if {p.name for p in (folder/'recordings').glob('*.json')} != expected_paths:
        raise ValueError('Incomplete/duplicate result coverage')
    for src in rows:
        r = read(folder/'recordings'/(digest([src['dataset'], src['recording_id']])+'.json'))
        if r['annotations']['sed']['status'] != 'valid' or r['source_sha256'] != src['source_audio_sha256']:
            raise ValueError('SED/source verification failed')
        if file_hash(src['audio_path']) != src['source_audio_sha256']:
            raise ValueError('Audio changed during run')
        if len(r['blocks']) != 1 or len(r['references']) != 1 or r['blocks'][0]['text'] != src['text']:
            raise ValueError('Official reference changed')
        skipped += bool(r['skipped_intervals'])
        retries += sum(s['retry_triggered'] for s in r['segments'])
        changed_boundaries += [(s['start_sample'], s['end_sample']) for s in r['segments']] != [tuple(x) for x in r['scopes']]
        block = r['blocks'][0]
        for version, field, scores in [('selected','transcript','scores'), ('default','default_transcript','default_scores')]:
            if block[field] != ' '.join(s[field] for s in r['segments']):
                raise ValueError('Transcript aggregation mismatch')
            for stage, rules in [('basic',False), ('normalized',True)]:
                a,b = [normalize_text(t, language='zh', normalize_numbers=rules, normalize_glyphs=rules) for t in (src['text'], block[field])]
                words = lambda t: [w for w in tokenizer.cut(''.join(t.split()), HMM=False) if w.strip()]
                for metric,x,y in [('cer',character_tokens(a),character_tokens(b)), ('wer',words(a),words(b))]:
                    counts = block[scores][stage][metric]
                    if counts['errors'] != Levenshtein.distance(x,y) or counts['reference_units'] != len(x):
                        raise ValueError('Independent edit distance mismatch')
                    if counts['errors'] != sum(counts[k] for k in ['substitutions','deletions','insertions']):
                        raise ValueError('Edit count mismatch')
                    add(total, {version+'/'+stage+'/'+metric:counts})
    summary = read(folder/'summary.json')
    if total != summary['full_scope_diagnostic_groups'][KEY]['metrics']:
        raise ValueError('Full scope aggregate mismatch')
    for path, sha in protocol['code_sha256'].items():
        if file_hash(path) != sha:
            raise ValueError('Code changed during evaluation: '+path)
    value = dict(samples=len(rows), metrics=total, coverage=summary['coverage'], retries=retries,
        samples_with_sed_exclusion=skipped, changed_segment_boundaries=changed_boundaries,
        input_sha256=file_hash(folder/'input.jsonl'), protocol_sha256=file_hash(OUT/'protocol.json'),
        summary_sha256=file_hash(folder/'summary.json'), independent_edit_distance_verified=True)
    save(folder/'verification.json',value)
    return value


def worker(rows, protocol, lane_id, progress):
    import jieba
    tokenizer = jieba.Tokenizer(); tokenizer.tmp_dir = str(OUT/f'tokenizer_{lane_id}')
    Path(tokenizer.tmp_dir).mkdir(exist_ok=True); tokenizer.initialize()
    lane = protocol['lanes'][lane_id]
    with ExitStack() as stack:
        clients = [QwenASRServing(lane['asr_url'],protocol['models']['asr']['model_path'],language='zh',read_timeout=240),
            QwenASRServing(lane['asr_url'],protocol['models']['asr']['model_path'],language='zh',repetition_penalty=1.1,read_timeout=240),
            QwenForcedAlignerServing(lane['aligner_url'],read_timeout=240),
            ATSTSEDServing('http://127.0.0.1:8015/v1/audio/events',read_timeout=240)]
        for c in clients:
            c.session.trust_env = False; stack.callback(c.cleanup)
        vad = evaluator = None
        for index,start in enumerate(range(0,len(rows),100)):
            if index % 2 != lane_id:
                continue
            folder = OUT/'batches'/f'{index:03d}'; folder.mkdir(parents=True,exist_ok=True)
            batch = rows[start:start+100]; inp = folder/'input.jsonl'
            content = ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in batch)
            if inp.exists() and inp.read_text() != content:
                raise ValueError('Frozen batch changed')
            inp.write_text(content)
            if not (folder/'verification.json').exists():
                p = Speech(clients[0],clients[2],str(inp),str(folder),protocol['asr_revision'],protocol['aligner_revision'],
                    retry_serving=clients[1],sed_serving=clients[3],sed_revision=protocol['sed_revision'])
                if vad is not None:
                    p.vad=vad; p.evaluator=evaluator
                p.forward(); vad,evaluator=p.vad,p.evaluator
            else:
                v=read(folder/'verification.json')
                if v['protocol_sha256']!=file_hash(OUT/'protocol.json') or v['summary_sha256']!=file_hash(folder/'summary.json'):
                    raise ValueError('Cached verification changed')
            result=verify(folder,batch,tokenizer,protocol)
            progress(index,result)


def publish(results, stage, elapsed):
    totals={}; coverage=collections.Counter()
    for r in results.values():
        add(totals,r['metrics']); coverage.update(r['coverage'])
    n=sum(r['samples'] for r in results.values())
    summary=dict(stage=stage,updated_at=now(),completed=n,total=7176,full_test_metrics=totals,
        coverage=dict(coverage),retries=sum(r['retries'] for r in results.values()),
        samples_with_sed_exclusion=sum(r['samples_with_sed_exclusion'] for r in results.values()),
        changed_segment_boundaries=sum(r['changed_segment_boundaries'] for r in results.values()),
        protocol_sha256=file_hash(OUT/'protocol.json'),
        primary_scope='All official references retained, including SED-skipped speech as deletions')
    save(OUT/'summary.json',summary)
    old=read(SOURCE/'evaluation/summary.json')['groups'][KEY]['metrics']
    page=['<!doctype html><meta charset="utf-8"><title>AISHELL-1 SED完整test复验</title>',
        '<style>body{max-width:1100px;margin:30px auto;font:16px/1.7 system-ui}td,th{padding:8px;border:1px solid #ccc}</style>',
        '<h1>AISHELL-1 完整test · SED开启复验</h1>',
        f'<p>{html.escape(stage)} · 已核验 {n}/7176。未完成时新分数仅为当前子集，不能与旧全量作改善比较。</p>',
        '<p>全部官方参考保留；SED排除造成的漏字照常计分。模型/规则冻结，无顺滑、语义豁免或说话人分离。</p>',
        '<p><a href="status.json">进度</a> · <a href="summary.json">汇总</a> · <a href="protocol.json">协议</a></p>',
        '<table><tr><th>版本</th><th>基础CER / WER</th><th>规则CER / WER</th></tr>']
    for label,metrics in [('旧版无SED（完整7176条）',old),('当前SED版本',totals)]:
        cells=[' / '.join(f"{metrics['selected/'+mode+'/'+m]['rate']:.4%}" for m in ['cer','wer']) if metrics else '待完成' for mode in ['basic','normalized']]
        page.append('<tr><td>'+label+'</td>'+''.join('<td>'+x+'</td>' for x in cells)+'</tr>')
    page.append('</table><p>SED排除样本：'+str(summary['samples_with_sed_exclusion'])+'；重试：'+str(summary['retries'])+'。</p>')
    for i in sorted(results):
        page.append(f'<a href="batches/{i:03d}/review.html">批次{i:03d}</a>　')
    (OUT/'review.html').write_text('\n'.join(page))
    state(stage,completed=n,total=7176,batches=len(results),elapsed_seconds=elapsed,
        remaining_seconds_estimate=(7176-n)*elapsed/n if n else None)
    a='<!-- aishell1-current-sed -->'; b='<!-- /aishell1-current-sed -->'
    body=f'{a}\n## AISHELL-1 最新SED流程完整test复验\n\n更新：{now()}；状态 `{stage}`，已独立核验 {n}/7176 条。SED必开、官方单句边界、中文Qwen3-ASR＋异常1.1重试、双路对齐；无顺滑或说话人分离。固定代码/模型/规则，复用本地音频，使用现有8202/8210和8402/8410服务。旧结果保留，新结果不筛除参考分母；SED排除造成的删除计入完整test。\n\n'
    if stage=='complete':
        body+='| 口径 | CER | WER |\n|---|---:|---:|\n'
        for mode,label in [('basic','基础清洗'),('normalized','数字/字形规则')]:
            body+=f"| {label} | {totals['selected/'+mode+'/cer']['rate']:.4%} | {totals['selected/'+mode+'/wer']['rate']:.4%} |\n"
        body+=f"\nSED排除样本{summary['samples_with_sed_exclusion']}，条件重试{summary['retries']}次；逐条独立编辑距离复算、输入哈希及全量覆盖校验通过。\n\n"
    else:
        body+='当前是运行进度，不能将部分分数写成最终test结果。\n\n'
    body+='[进度](../evidence/capacity/official_benchmarks/aishell1_test/sed_evaluation/status.json) · [复核/对照](../evidence/capacity/official_benchmarks/aishell1_test/sed_evaluation/review.html) · [冻结协议](../evidence/capacity/official_benchmarks/aishell1_test/sed_evaluation/protocol.json)\n'+b+'\n'
    with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=ROOT/'data_registry/CAPACITY.md'; text=p.read_text()
        text=text[:text.index(a)]+body+text[text.index(b)+len(b):] if a in text else body+'\n'+text
        tmp=p.with_suffix('.aishell-sed.tmp');tmp.write_text(text);tmp.replace(p)


def main():
    import threading
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            rows,protocol=prepare()
            import requests
            with requests.Session() as session:
                session.trust_env=False
                for lane in protocol['lanes']:
                    r=session.get(lane['asr_url'].replace('/audio/transcriptions','/models'),timeout=15);r.raise_for_status()
                    if protocol['models']['asr']['model_path'] not in [m['id'] for m in r.json()['data']]:
                        raise ValueError('Unexpected ASR service model')
                    r=session.get(lane['aligner_url'].replace('/v1/align','/health'),timeout=15);r.raise_for_status()
                    if r.json().get('model')!=protocol['models']['aligner']['model_path']:
                        raise ValueError('Unexpected aligner service model')
                session.get('http://127.0.0.1:8015/health',timeout=15).raise_for_status()
            started=time.monotonic(); results={}; mutex=threading.Lock()
            publish(results,'running',0)
            def progress(index,value):
                with mutex:
                    results[index]=value;publish(results,'running',time.monotonic()-started)
            with ThreadPoolExecutor(max_workers=2) as pool:
                for f in as_completed([pool.submit(worker,rows,protocol,i,progress) for i in range(2)]):
                    f.result()
            if sum(r['samples'] for r in results.values())!=7176:
                raise ValueError('Incomplete final test')
            save(OUT/'verification.json',dict(samples=7176,batches=len(results),all_references_preserved=True,
                independent_counts_verified=True,sed_required=True,protocol_sha256=file_hash(OUT/'protocol.json')))
            publish(results,'complete',time.monotonic()-started)
        except Exception as exc:
            state('failed',error_type=type(exc).__name__,reason=str(exc),resumable=True)
            raise


if __name__=='__main__':
    main()
