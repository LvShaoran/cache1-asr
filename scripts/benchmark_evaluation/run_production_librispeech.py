"""Frozen train-only selection followed by single-lane mandatory-SED processing."""
import collections
from contextlib import ExitStack
import fcntl
import hashlib
import html
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import time

from run_official_aishell1 import ROOT, now, save, freeze, model_revision
from dataflow.utils.speech.benchmark import file_hash, digest

ACQ = ROOT/'evidence/capacity/production_1000h/english_acquisition'
OUT = ROOT/'evidence/capacity/production_1000h/librispeech_processing'
DATA = ROOT/'datasets/librispeech/production_train'
MODEL = '/data/lsr/models/Qwen3-ASR-1.7B'
ALIGN = '/data/lsr/models/Qwen3-ForcedAligner-0.6B'


def read(p):
    return json.loads(Path(p).read_text())


def lines(p):
    with Path(p).open() as f:
        return [json.loads(s) for s in f if s.strip()]


def state(stage, **fields):
    value = dict(stage=stage, updated_at=now(), pid=os.getpid(), sed_required=True,
                 diarization=False, lanes=1, **fields)
    save(OUT/'status.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)
    # Keep the original download history, but point its current LibriSpeech task
    # to the user-authorized processing follow-up.
    p = ACQ/'status.json'
    a = read(p)
    a.update(stage='librispeech_'+stage, updated_at=now(), download_only=False,
             processing_status=str(OUT/'status.json'),
             pipeline_followup_authorized=True,
             remaining='See LibriSpeech processing status; AMI processing not started')
    a['tasks']['librispeech'].update(stage=stage, processing_status=str(OUT/'status.json'))
    save(p, a)


def frozen_lines(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    content = ''.join(json.dumps(x, ensure_ascii=False)+'\n' for x in rows)
    if p.exists():
        assert p.read_text() == content, 'Frozen input changed: '+str(p)
    else:
        tmp = p.with_suffix('.jsonl.tmp')
        tmp.write_text(content)
        tmp.replace(p)


def prepare():
    import soundfile as sf
    plan = read(ACQ/'plan.json')
    ex = read(plan['exclusions_path'])
    for p in [plan['exclusions_path'],
              str(ROOT/'evidence/capacity/benchmark_composition/reproduction/recordings.jsonl'),
              plan['librispeech']['existing_manifest']]:
        assert file_hash(p) == plan['protected'][p], 'Acquisition source changed: '+p
    specs = [plan['librispeech']['reuse_archive'], plan['librispeech']['download_archive']]
    forbidden_ids = set(ex['benchmark_recording_ids'])
    forbidden_sp = set(ex['libri_excluded_speakers'])
    forbidden_books = set(ex['libri_excluded_holdout_books'])
    forbidden_hashes = set(ex['benchmark_audio_hashes'])
    target = plan['targets_hours']['librispeech_selected_total']*3600
    if (OUT/'selection_verification.json').exists():
        v = read(OUT/'selection_verification.json')
        assert file_hash(OUT/'input.jsonl') == v['input_sha256']
        assert file_hash(ACQ/'plan.json') == v['acquisition_plan_sha256']
        assert file_hash(plan['exclusions_path']) == v['exclusions_sha256']
        return lines(OUT/'input.jsonl')
    state('verifying_source_archives', target_hours=target/3600)
    for spec in specs:
        p = Path(spec['path'])
        assert p.stat().st_size == spec['bytes'] and file_hash(p) == spec['sha256']
    meta = Path(plan['librispeech']['metadata_directory'])
    chapters = {}
    for l in (meta/'CHAPTERS.TXT').read_text().splitlines():
        if l.strip() and not l.startswith(';'):
            x = [v.strip() for v in l.split('|')]
            chapters[x[0]] = x
    rows = []
    seen = set()
    pcm_seen = set()
    hashes = set()
    seconds = 0.
    excluded = collections.Counter()
    references = {}
    old = lines(plan['librispeech']['existing_manifest'])
    reused = 0

    def eligible(sid, speaker, chapter, split):
        if sid in forbidden_ids or speaker in forbidden_sp:
            return False
        c = chapters[chapter]
        assert c[1] == speaker and c[3] == split
        return c[5] not in forbidden_books

    def admit(sid, speaker, chapter, split, path, payload, text=None):
        nonlocal seconds
        if sid in seen:
            return False
        assert len(payload) < 64*1024*1024
        native_hash = hashlib.sha256(payload).hexdigest()
        if native_hash in forbidden_hashes or native_hash in hashes:
            excluded['duplicate_or_benchmark_file_hash'] += 1
            return False
        pcm_hash = hashlib.sha256()
        frames = 0
        with sf.SoundFile(io.BytesIO(payload)) as f:
            assert f.samplerate == 16000 and f.channels == 1 and f.frames > 0
            expected = f.frames
            for block in f.blocks(blocksize=65536, dtype='int16', always_2d=True):
                frames += len(block)
                pcm_hash.update(block.astype('<i2', copy=False).tobytes())
        assert frames == expected
        pcm = pcm_hash.hexdigest()
        if pcm in pcm_seen:
            excluded['duplicate_pcm'] += 1
            return False
        path = Path(path)
        if path.exists():
            assert file_hash(path) == native_hash, 'Existing audio differs'
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix('.flac.part')
            part.write_bytes(payload)
            part.replace(path)
        row = dict(dataset='librispeech_production', recording_id=sid, speaker_id=speaker,
                   chapter_id=chapter, book_id=chapters[chapter][5], language='en', split='development',
                   collection_role='production_candidate',
                   official_split=split, strategy='provided_segments', audio_path=str(path),
                   source_duration_seconds=frames/16000, frames=frames,
                   audio_sha256=native_hash, decoded_pcm16le_sha256=pcm,
                   full_decode_passed=True, source_repo=plan['librispeech']['source_repo'],
                   source_revision=plan['librispeech']['revision'])
        if text is not None:
            row['text'] = text
        rows.append(row)
        seen.add(sid)
        hashes.add(native_hash)
        pcm_seen.add(pcm)
        seconds += frames/16000
        return True

    state('selecting_and_extracting', target_hours=target/3600)
    for r in old:
        if r['collection_role'] != 'development':
            continue
        sid = r['sample_id']
        if eligible(sid, r['speaker_id'], r['chapter_id'], r['official_split']):
            p = Path(r['audio_path'])
            assert file_hash(p) == r['audio_sha256']
            reused += int(admit(sid, r['speaker_id'], r['chapter_id'],
                                r['official_split'], p, p.read_bytes(), r['reference_original']))
    assert reused == plan['librispeech']['existing_reusable_records']
    for spec, split in zip(specs, ['train-clean-100', 'train-clean-360']):
        state('selecting_and_extracting', archive=split, selected=len(rows),
              selected_hours=seconds/3600, target_hours=target/3600, reused_audio=reused)
        # Stream archive, bounded per-file payload; never expand all audio in RAM.
        with tarfile.open(spec['path'], 'r|gz') as tar:
            for member in tar:
                parts = Path(member.name).parts
                assert not Path(member.name).is_absolute() and '..' not in parts
                assert member.isfile() or member.isdir(), 'Archive links are not accepted'
                if not member.isfile() or len(parts) != 5 or parts[:2] != ('LibriSpeech', split):
                    continue
                speaker, chapter, name = parts[2:]
                assert member.size < 64*1024*1024
                if name.endswith('.trans.txt'):
                    with tar.extractfile(member) as f:
                        text = f.read().decode('utf-8')
                    for line in text.splitlines():
                        sid, ref = line.split(maxsplit=1)
                        if sid in references:
                            assert references[sid] == ref
                        references[sid] = ref
                elif name.endswith('.flac') and seconds < target:
                    sid = Path(name).stem
                    if sid not in seen and eligible(sid, speaker, chapter, split):
                        with tar.extractfile(member) as f:
                            payload = f.read()
                        admit(sid, speaker, chapter, split,
                              DATA/split/speaker/chapter/name, payload)
                        if len(rows) % 500 == 0:
                            state('selecting_and_extracting', archive=split, selected=len(rows),
                                  selected_hours=seconds/3600, target_hours=target/3600)
                # Current chapter transcript can appear after its FLAC members.
                if seconds >= target and all('text' in r or r['recording_id'] in references for r in rows):
                    break
        if seconds >= target:
            break
    assert seconds >= target, 'Eligible training pool smaller than frozen quota'
    for r in rows:
        if 'text' not in r:
            r['text'] = references[r['recording_id']]
        assert r['text'].strip()
        assert eligible(r['recording_id'], r['speaker_id'], r['chapter_id'], r['official_split'])
    frozen_lines(OUT/'input.jsonl', rows)
    verification = dict(stage='passed', recordings=len(rows), hours=seconds/3600,
        target_hours=target/3600, overshoot_seconds=seconds-target, reused_existing_audio=reused,
        official_split_hours={split:sum(r['source_duration_seconds'] for r in rows
                                       if r['official_split']==split)/3600
                              for split in ['train-clean-100','train-clean-360']},
        benchmark_id_overlap=0, reserved_speaker_overlap=0, reserved_book_overlap=0,
        benchmark_file_hash_overlap=0, duplicate_pcm_groups=0, full_decode_passed=True,
        exclusions=dict(excluded), input_sha256=file_hash(OUT/'input.jsonl'),
        acquisition_plan_sha256=file_hash(ACQ/'plan.json'),
        exclusions_sha256=file_hash(plan['exclusions_path']),
        note='File hashes and IDs checked; no cross-corpus acoustic near-duplicate detection.')
    save(OUT/'selection_verification.json', verification)
    return rows


def configuration():
    import requests
    from dataflow.utils.speech.sed_routing import POLICY
    p = OUT/'protocol.json'
    if p.exists():
        config = read(p)
        for name,h in config['protected'].items():
            assert file_hash(name) == h, 'Frozen code/model changed: '+name
        return config
    state('checking_services_and_freezing_protocol')
    with requests.Session() as s:
        s.trust_env = False
        for port in [8002,8010,8015]:
            response=s.get(f'http://127.0.0.1:{port}/health',timeout=15)
            response.raise_for_status()
        response=s.get('http://127.0.0.1:8002/v1/models',timeout=15)
        response.raise_for_status()
        assert MODEL in [r['id'] for r in response.json()['data']]
    models = {name:model_revision(path,Path('/data/lsr/local_services')/(name+'.json'))
              for name,path in [('asr',MODEL),('aligner',ALIGN)]}
    files = [Path(__file__), ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines/core_speech_benchmark_pipeline.py',
        ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines/core_speech_benchmark_pipeline.py',
        ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines/core_speech_benchmark_pipeline.py']
    files += list((ROOT/'DataFlow/dataflow/utils/speech').glob('*.py'))
    files += list((ROOT/'DataFlow/dataflow/operators/core_speech').rglob('*.py'))
    files += [ROOT/'DataFlow/dataflow/serving'/n for n in ['qwen_asr_serving.py',
        'api_asr_serving.py','qwen_forced_aligner_serving.py','atst_sed_serving.py']]
    sed_files = [Path('/data/lsr/atst-sed-service/server.py'),Path('/data/lsr/models/atst-f/ATST-F_strong_1.pt')]
    protected = {str(f):file_hash(f) for f in files+sed_files}
    for m in models.values():
        protected.update({str(Path(m['model_path'])/n):h for n,h in m['model_files'].items()})
    config = dict(version='production-libri-sed-v1',model=MODEL,models=models,
        asr_revision=digest(models['asr']),aligner_revision=digest(models['aligner']),
        sed_revision=digest({str(p):protected[str(p)] for p in sed_files}),
        asr_url='http://127.0.0.1:8002/v1/audio/transcriptions',
        aligner_url='http://127.0.0.1:8010/v1/align',
        sed_url='http://127.0.0.1:8015/v1/audio/events',
        sed_required=True,diarization=False,strategy='provided_segments',policy=POLICY,
        batch_size=100,first_batch_size=4,lanes=1,protected=protected,
        selection='Frozen original training clips; no CER-based exclusion',
        scoring='Full-reference diagnostic and separate SED-retained subset; not test benchmark',
        completed_input_hours='Unique original duration, including SED-skipped input',
        retry='Existing pipeline conditional repetition retry 1.1, reference-independent')
    freeze(p,config)
    return config


def accumulate(total, metrics):
    for k,m in metrics.items():
        t=total.setdefault(k,dict(errors=0,reference_units=0,substitutions=0,deletions=0,insertions=0))
        for f in ['errors','reference_units','substitutions','deletions','insertions']:
            t[f]+=m[f]
        t['rate']=t['errors']/t['reference_units'] if t['reference_units'] else None


def verify(folder, rows):
    from rapidfuzz.distance import Levenshtein
    from dataflow.utils.speech.error_rates import normalize_text, character_tokens
    counts={}
    result_hashes={}
    for src in rows:
        path=folder/'recordings'/(digest([src['dataset'],src['recording_id']])+'.json')
        row=read(path);result_hashes[str(path)]=file_hash(path)
        assert row['source_sha256']==src['audio_sha256']
        assert row['annotations']['sed']['status']=='valid'
        assert row['annotations']['diarization']['status']=='not_run'
        assert len(row['references'])==len(row['blocks'])==1
        block=row['blocks'][0]
        assert block['text']==src['text']
        for version,field,scorefield in [('selected','transcript','scores'),('default','default_transcript','default_scores')]:
            for stage,rules in [('basic',False),('normalized',True)]:
                a,b=[normalize_text(t,language='en',normalize_numbers=rules,normalize_glyphs=rules)
                     for t in [src['text'],block[field]]]
                for name,x,y in [('cer',character_tokens(a),character_tokens(b)),('wer',a.split(),b.split())]:
                    m=block[scorefield][stage][name]
                    assert m['errors']==Levenshtein.distance(x,y) and m['reference_units']==len(x)
                    assert m['errors']==sum(m[k] for k in ['substitutions','deletions','insertions'])
                    accumulate(counts,{version+'/'+stage+'/'+name:m})
    summary=read(folder/'summary.json')
    key='librispeech_production/en/provided_segments/development'
    assert counts==summary['full_scope_diagnostic_groups'][key]['metrics']
    value=dict(status='passed',clips=len(rows),sed_required=True,diarization=False,
               independent_counts_verified=True,metrics=counts,result_sha256=result_hashes,
               summary_sha256=file_hash(folder/'summary.json'),input_sha256=file_hash(folder/'input.jsonl'))
    save(folder/'verification.json',value)
    return summary


def evaluate(rows,config):
    from dataflow.example.CoreSpeech.delivery.pipeline import SpeechDeliveryPipeline as SpeechProcessingPipeline
    from dataflow.serving.qwen_asr_serving import QwenASRServing
    from dataflow.serving.qwen_forced_aligner_serving import QwenForcedAlignerServing
    from dataflow.serving.atst_sed_serving import ATSTSEDServing
    batches=[rows[:4]]+[rows[i:i+100] for i in range(4,len(rows),100)]
    totals={};subset={};coverage=collections.Counter();completed=0;seconds=0.
    started=time.monotonic();links=[];vad=evaluator=None
    with ExitStack() as stack:
        clients=[QwenASRServing(config['asr_url'],MODEL,language='en',read_timeout=240),
            QwenASRServing(config['asr_url'],MODEL,language='en',read_timeout=240,repetition_penalty=1.1),
            QwenForcedAlignerServing(config['aligner_url'],read_timeout=180),
            ATSTSEDServing(config['sed_url'],read_timeout=240)]
        for c in clients:
            c.session.trust_env=False;stack.callback(c.cleanup)
        for index,batch in enumerate(batches):
            folder=OUT/'batches'/f'{index:04d}';folder.mkdir(parents=True,exist_ok=True)
            frozen_lines(folder/'input.jsonl',batch)
            state('processing',completed=completed,total=len(rows),completed_input_hours=seconds/3600,
                  total_input_hours=sum(r['source_duration_seconds'] for r in rows)/3600,
                  current_batch=index,total_batches=len(batches),batch_status=str(folder/'status.json'),
                  batch_size=len(batch))
            if (folder/'verification.json').exists():
                v=read(folder/'verification.json')
                assert file_hash(folder/'summary.json')==v['summary_sha256']
                assert file_hash(folder/'input.jsonl')==v['input_sha256']
                assert all(file_hash(p)==h for p,h in v['result_sha256'].items())
                summary=read(folder/'summary.json')
            else:
                pipeline=SpeechProcessingPipeline(clients[0],clients[2],str(folder/'input.jsonl'),str(folder),
                    config['asr_revision'],config['aligner_revision'],retry_serving=clients[1],
                    sed_serving=clients[3],sed_revision=config['sed_revision'])
                assert pipeline.diarization is None and pipeline.sed is not None
                if vad is not None:
                    pipeline.vad=vad;pipeline.evaluator=evaluator
                pipeline.forward()
                vad,evaluator=pipeline.vad,pipeline.evaluator
                summary=verify(folder,batch)
            key='librispeech_production/en/provided_segments/development'
            accumulate(totals,summary['full_scope_diagnostic_groups'][key]['metrics'])
            accumulate(subset,summary['groups'].get(key,{}).get('metrics',{}))
            coverage.update(summary['coverage'])
            completed+=len(batch);seconds+=sum(r['source_duration_seconds'] for r in batch)
            save(OUT/'summary.json',dict(stage='complete' if completed==len(rows) else 'running',
                updated_at=now(),completed=completed,total=len(rows),completed_input_hours=seconds/3600,
                full_reference_diagnostic_metrics=totals,sed_retained_subset_metrics=subset,
                coverage=dict(coverage),elapsed_seconds=time.monotonic()-started,
                scope='Train production batch, not held-out benchmark; no automatic human acceptance'))
            links.append(f'<li><a href="batches/{index:04d}/review.html">批次 {index:04d}：{len(batch)}条</a></li>')
            (OUT/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>LibriSpeech生产复核</title>'
                f'<h1>LibriSpeech train · SED开启</h1><p>已完成 {completed}/{len(rows)} 条，{seconds/3600:.3f}小时。'
                '单人短句，diarization关闭；原始参考保留。此为生产数据诊断，不是benchmark成绩。</p><ul>'
                +''.join(links)+'</ul>')
    state('complete',completed=completed,total=len(rows),completed_input_hours=seconds/3600,
          summary=str(OUT/'summary.json'),review=str(OUT/'review.html'))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            config=configuration()
            rows=prepare()
            evaluate(rows,config)
        except Exception as e:
            prior=read(OUT/'status.json') if (OUT/'status.json').exists() else {}
            state('failed',error_type=type(e).__name__,error=str(e)[:300],
                  last_progress={k:prior[k] for k in ['completed','total','current_batch','selected','selected_hours'] if k in prior})
            raise


if __name__=='__main__':
    main()
