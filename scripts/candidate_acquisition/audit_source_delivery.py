"""Freeze the core-only delivery view and audit its source audio/annotations."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import math
import shutil
import soundfile as sf
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path('/data/lsr/dataflow')
BASE = ROOT/'evidence/capacity/production_1000h/composition'
OUT = BASE/'coverage_delivery'
CAP = ROOT/'evidence/capacity/production_1000h'
JOBS = CAP/'delivery_packaging/jobs.jsonl'
ARCHIVE = OUT/'versions/coverage_v4_before_core_only'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_csv(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def resolve(path):
    candidates = [str(path), str(path).replace('/data/user/lsr/', '/data/lsr/dataflow/'),
                  str(path).replace('/data/user/lsr/', '/data/lsr/')]
    for candidate in candidates:
        if Path(candidate).is_file():
            return Path(candidate)
    raise FileNotFoundError(str(path))


def switch_to_core():
    if ARCHIVE.exists():
        raise RuntimeError(f'Archive already exists; inspect before rerun: {ARCHIVE}')
    ARCHIVE.mkdir(parents=True)
    for p in OUT.iterdir():
        if p.is_file():
            shutil.copy2(p, ARCHIVE/p.name)
    shutil.copy2(BASE/'upload_plan.json', ARCHIVE/'upload_plan.json')
    save_json(ARCHIVE/'archive_hashes.json', {p.name: sha(p) for p in ARCHIVE.iterdir() if p.is_file()})

    rows = load_csv(OUT/'core_selected_units.csv')
    assert len(rows) == 296742
    old = json.loads((OUT/'metrics.json').read_text())
    core = old['by_package']['core']
    language = defaultdict(list)
    scenes = defaultdict(list)
    datasets = defaultdict(list)
    for r in rows:
        for k in ['seconds']:
            r[k] = float(r[k])
        for k in ['cer_errors','cer_units','wer_errors','wer_units']:
            r[k] = int(r[k])
        datasets[r['dataset']].append(r)
        language[r['language']].append(r)
        scenes[r['language']+'_'+r['scene']].append(r)

    def aggregate(group):
        x = list(group)
        result = dict(units=len(x), hours=sum(r['seconds'] for r in x)/3600)
        for metric in ['cer','wer']:
            errors = sum(r[metric+'_errors'] for r in x)
            units = sum(r[metric+'_units'] for r in x)
            result[metric] = dict(errors=errors, reference_units=units, rate=errors/units if units else None)
        return result

    metrics = dict(old)
    metrics.update(computed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
                   all=core, by_package={'core':core},
                   by_dataset={k:aggregate(v) for k,v in sorted(datasets.items())},
                   by_language={k:aggregate(v) for k,v in sorted(language.items())},
                   by_scene={k:aggregate(v) for k,v in sorted(scenes.items())},
                   selected_units_sha256=hashlib.sha256((OUT/'core_selected_units.csv').read_bytes()).hexdigest(),
                   package_scope='core_only; Emilia extension remains archived separately')
    metrics['excluding_timing_invalid'] = core
    metrics['by_language_excluding_timing_invalid'] = metrics['by_language']
    metrics['notes'].append('Current delivery scope is the 1016.979670-hour core only; 183-hour Emilia extension is excluded and preserved separately.')
    shutil.copy2(OUT/'core_selected_units.csv', OUT/'selected_units.csv')
    shutil.copy2(OUT/'core_selected_units.jsonl', OUT/'selected_units.jsonl')
    save_json(OUT/'metrics.json', metrics)

    partition = [r for r in load_csv(OUT/'delivery_partition.csv') if r['package']=='core']
    assert len(partition) == len(rows)
    save_csv(OUT/'delivery_partition.csv', partition)
    status = load_csv(OUT/'processing_status.csv')
    for r in status:
        m = metrics['by_dataset'][r['dataset']]
        r.update(units=str(m['units']), hours=f"{m['hours']:.6f}",
                 extension_units='0', extension_hours='0.000000',
                 core_units=str(m['units']), core_hours=f"{m['hours']:.6f}")
    save_csv(OUT/'processing_status.csv', status)
    plan = json.loads((BASE/'upload_plan.json').read_text())
    plan.update(status='core_selection_frozen_source_annotation_audit_pending',
                candidate_selected_sha256=metrics['selected_units_sha256'],
                target_unique_audio_hours=core['hours'], candidate_version='coverage-v4-core-only')
    plan['user_decisions']['delivery_processing_scope'] = 'Core only: selected source audio plus project annotations and source references; 183h Emilia extension deferred'
    plan['user_decisions']['exclude_extension_emilia_183h'] = True
    plan['delivery_groups'].update(core_unique_hours=core['hours'], optional_extension_unique_hours=0,
        combined_unique_hours=core['hours'], core_without_restricted_hours=core['hours']-plan['delivery_groups']['restricted_sources_core_hours'],
        combined_without_restricted_hours=core['hours']-plan['delivery_groups']['restricted_sources_core_hours'],
        extension_manifest_local=str(ARCHIVE/'selected_units.csv'))
    save_json(BASE/'upload_plan.json', plan)

    inventory = json.loads((OUT/'source_delivery_inventory.json').read_text())
    selected = {(r['dataset'],r['id']) for r in rows}
    jobs = [json.loads(line) for line in JOBS.open()]
    selected_jobs = [j for j in jobs if (j['dataset'],j['unit']) in selected]
    assert {(j['dataset'],j['unit']) for j in selected_jobs} == selected
    source_paths = defaultdict(set)
    for j in selected_jobs:
        r = json.loads(Path(j['path']).read_text())
        src = r.get('source_record', r)
        source = src.get('original_audio_path') or src.get('audio_path')
        if j['kind']=='globe':
            source = r['audio_path']
        source_paths[j['dataset']].add(str(resolve(source)))
    sizes = {p:Path(p).stat().st_size for paths in source_paths.values() for p in paths}
    invrows=[]
    for ds, paths in sorted(source_paths.items()):
        previous=next(x for x in inventory['by_dataset'] if x['dataset']==ds)
        n=sum(sizes[p] for p in paths)
        invrows.append(dict(dataset=ds, selected_units=metrics['by_dataset'][ds]['units'],
            selected_hours=metrics['by_dataset'][ds]['hours'], source_format=previous['source_format'],
            source_files=len(paths), source_bytes=n, source_GB=n/1e9,
            annotation_fields=previous.get('annotation_fields','see schema audit'),
            annotation_delivery_format='UTF-8 JSONL',
            notes=previous.get('notes','')))
    save_csv(OUT/'source_delivery_inventory.csv', invrows)
    inventory.update(updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        status='core_only_inventory; content_audit_pending', selection_version='coverage-v4-core-only',
        selected_sha256=metrics['selected_units_sha256'],selected_units=len(rows),by_dataset=invrows,
        estimate=dict(source_audio_GB=sum(r['source_bytes'] for r in invrows)/1e9,
                      previous_183h_extension_excluded=True),
        limitations=inventory['limitations']+['Current table excludes the optional 183-hour Emilia extension.'])
    save_json(OUT/'source_delivery_inventory.json', inventory)


def alignment_status(value):
    if value is None:
        return 'missing'
    if isinstance(value, dict):
        return value.get('status','unknown')
    return 'valid' if value else 'missing'


def audit_job(job):
    p=Path(job['path']); record=json.loads(p.read_text()); ds=job['dataset']
    src=record.get('source_record',record)
    source_value = src.get('original_audio_path') or src.get('audio_path')
    source_hash = src.get('original_audio_sha256') or src.get('source_audio_sha256') or src.get('audio_sha256')
    if job['kind']=='globe':
        source_value=record['audio_path'];source_hash=record['audio_sha256']
    source=resolve(source_value)
    info=sf.info(str(source))
    errors=[]
    if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
        errors.append('invalid_audio_header')
    if source_hash and len(source_hash)!=64:
        errors.append('invalid_expected_audio_sha256')
    annotation_value=src.get('original_annotation_path') or src.get('source_annotation_path') or src.get('annotation_path')
    annotation_expected=src.get('original_annotation_sha256') or src.get('source_annotation_sha256')
    if annotation_value:
        try:
            annotation_path=resolve(annotation_value)
            if annotation_expected and sha(annotation_path)!=annotation_expected:errors.append('source_reference_file_hash_mismatch')
            if annotation_path.suffix=='.json':json.loads(annotation_path.read_text())
            else:annotation_path.read_text(encoding='utf-8-sig')
        except Exception as e:errors.append('source_reference_unreadable_'+type(e).__name__)
    normalized=resolve(record.get('normalized_audio',{}).get('path') or record.get('normalized_audio_path'))
    norm=sf.info(str(normalized))
    if (norm.samplerate,norm.channels,norm.subtype)!=(16000,1,'PCM_16'):errors.append('unexpected_normalized_format')
    offset=0.0
    channel_policy='mono' if info.channels==1 else 'downmix'
    if src.get('original_audio_path'):
        offset=src['source_start_sample']/src['source_sample_rate']
        channel_policy='channel_'+str(src.get('channel_index'))
        if src.get('source_sample_rate')!=info.samplerate:errors.append('source_sample_rate_mismatch')
        if not isinstance(src.get('channel_index'),int) or not 0<=src['channel_index']<info.channels:errors.append('invalid_source_channel')
        if not 0<=src['source_start_sample']<src['source_end_sample']<=info.frames:errors.append('source_crop_out_of_bounds')
        if abs(norm.duration-(src['source_end_sample']-src['source_start_sample'])/info.samplerate)>0.002:errors.append('source_crop_normalized_duration_mismatch')
    else:
        if abs(norm.duration-info.duration)>0.08:errors.append('source_normalized_duration_mismatch_gt80ms')
        if 'processing_channel' in src:
            channel_policy='channel_'+str(src['processing_channel'])
            if not 0<=src['processing_channel']<info.channels:errors.append('invalid_processing_channel')
    segments=record.get('segments') or []
    references=record.get('references') or []
    if job['kind']=='globe':
        segments=[dict(id='segment',transcript=record['transcript'],start_sample=0,end_sample=norm.frames,
                       asr_alignment=dict(status=alignment_status(record.get('asr_alignment')),items=record.get('asr_alignment') or []))]
        references=[dict(id='reference',text=record['reference'],start_seconds=0,end_seconds=norm.duration,
                         reference_alignment=dict(status=alignment_status(record.get('reference_alignment')),items=record.get('reference_alignment') or []))]
    if not segments: errors.append('no_asr_segments')
    if not references: errors.append('no_source_references')
    for i,s in enumerate(segments):
        if not isinstance(s.get('transcript'),str): errors.append(f'segment_{i}_transcript_not_string')
        a,b=s.get('start_sample'),s.get('end_sample')
        if not isinstance(a,int) or not isinstance(b,int) or a<0 or b<a or b>norm.frames:
            errors.append(f'segment_{i}_invalid_sample_range')
        dur=(b-a)/16000 if isinstance(a,int) and isinstance(b,int) and b>=a else None
        align=s.get('asr_alignment')
        status=alignment_status(align)
        if status not in ['valid','empty_text']:errors.append('asr_alignment_status_'+str(status))
        if status=='valid' and not align.get('items'):errors.append('asr_alignment_valid_empty')
        if status=='valid' and isinstance(align,dict):
            for item in align.get('items',[]):
                x,y=item.get('start_seconds'),item.get('end_seconds')
                if not isinstance(x,(int,float)) or not isinstance(y,(int,float)) or not math.isfinite(x+y) or x<0 or y<x or (dur is not None and y>dur+0.001):
                    errors.append(f'segment_{i}_alignment_time_out_of_segment')
                    break
    for i,r in enumerate(references):
        if not isinstance(r.get('text'),str): errors.append(f'reference_{i}_text_not_string')
        a,b=r.get('start_seconds'),r.get('end_seconds')
        if not isinstance(a,(int,float)) or not isinstance(b,(int,float)) or not math.isfinite(a+b) or a<0 or b<a or b>norm.duration+0.001:
            errors.append(f'reference_{i}_invalid_time_range')
        align=r.get('reference_alignment')
        if alignment_status(align) not in ['valid','empty_text']:errors.append('reference_alignment_status_'+str(alignment_status(align)))
        if alignment_status(align)=='valid' and not align.get('items'):errors.append('reference_alignment_valid_empty')
        if alignment_status(align)=='valid' and isinstance(align,dict):
            ref_dur=(b-a) if isinstance(a,(int,float)) and isinstance(b,(int,float)) else None
            for item in align.get('items',[]):
                x,y=item.get('start_seconds'),item.get('end_seconds')
                if not isinstance(x,(int,float)) or not isinstance(y,(int,float)) or not math.isfinite(x+y) or x<0 or y<x or (ref_dur is not None and y>ref_dur+0.001):
                    errors.append(f'reference_{i}_alignment_time_out_of_reference')
                    break
    segment_ids={s.get('id') for s in segments};reference_ids={r.get('id') for r in references}
    if len(segment_ids)!=len(segments):errors.append('duplicate_segment_ids')
    if len(reference_ids)!=len(references):errors.append('duplicate_reference_ids')
    counts={k:0 for k in ['cer_errors','cer_units','wer_errors','wer_units']}
    for block in record.get('blocks',[]):
        if not set(block.get('segment_ids',[]))<=segment_ids or not set(block.get('reference_ids',[]))<=reference_ids:errors.append('broken_block_links')
        for u in ['cer','wer']:
            c=block['scores']['normalized'][u]
            if c['errors']!=c['substitutions']+c['deletions']+c['insertions']:errors.append('invalid_score_error_sum')
            counts[u+'_errors']+=c['errors'];counts[u+'_units']+=c['reference_units']
    sed=record.get('annotations',{}).get('sed',{'status':'not_run'})
    if (sed.get('status')=='not_run')!=(ds in ['Emilia','GLOBE']):errors.append('unexpected_sed_status')
    for e in sed.get('items') or []:
        a,b=e.get('start_seconds'),e.get('end_seconds')
        if not isinstance(a,(int,float)) or not isinstance(b,(int,float)) or not math.isfinite(a+b) or a<0 or b<a or b>norm.duration+0.001:errors.append('sed_event_out_of_range')
    normalized_hash=record.get('normalized_audio',{}).get('sha256') or record.get('normalized_audio_sha256')
    if normalized_hash and sha(normalized)!=normalized_hash:errors.append('normalized_hash_mismatch')
    return dict(dataset=ds,unit=job['unit'],source_path=str(source),source_bytes=source.stat().st_size,
        format=info.format,subtype=info.subtype,sample_rate=info.samplerate,channels=info.channels,
        frames=info.frames,duration=info.duration,source_hash_expected=source_hash,
        segment_count=len(segments),reference_count=len(references),
        asr_alignment_status=Counter(alignment_status(s.get('asr_alignment')) for s in segments),
        reference_alignment_status=Counter(alignment_status(r.get('reference_alignment')) for r in references),
        errors=errors,record_path=str(p),record_sha256=sha(p),normalized_path=str(normalized),
        normalized_frames=norm.frames,offset_seconds=offset,channel_policy=channel_policy,
        schema=(record.get('strategy'),job['kind']),counts=counts,
        fields=dict(top=sorted(record),segment=sorted(set().union(*(set(s) for s in segments))),
                    reference=sorted(set().union(*(set(r) for r in references))),
                    source=sorted(src)))


def run_audit():
    units={(r['dataset'],r['id']) for r in load_csv(OUT/'selected_units.csv')}
    jobs=[json.loads(line) for line in JOBS.open()]
    jobs=[j for j in jobs if (j['dataset'],j['unit']) in units]
    assert {(j['dataset'],j['unit']) for j in jobs}==units
    per_dataset=defaultdict(lambda:dict(units=set(),formats=set(),extensions=set(),source_paths={},
        source_bytes=0,records=0,segments=0,references=0,asr_status=Counter(),ref_status=Counter(),
        schema_variants=set(),errors=Counter(),mappings=Counter(),channel_policies=Counter(),fields=defaultdict(set)))
    unique={}
    start=time.monotonic()
    issue_path=OUT/'source_annotation_audit_issues.jsonl'
    issue_path.write_text('')
    mapping_file=(OUT/'source_annotation_mapping.jsonl').open('w')
    error_records=0
    unit_counts=defaultdict(Counter)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for offset in range(0,len(jobs),512):
            results=list(pool.map(audit_job,jobs[offset:offset+512]))
            for result in results:
                ds=result['dataset'];g=per_dataset[ds];g['units'].add(result['unit']);g['records']+=1
                g['segments']+=result['segment_count'];g['references']+=result['reference_count']
                g['asr_status'].update(result['asr_alignment_status']);g['ref_status'].update(result['reference_alignment_status'])
                g['schema_variants'].add(result['schema'])
                g['channel_policies'][result['channel_policy']]+=1
                for k,v in result['fields'].items():g['fields'][k].update(v)
                g['errors'].update(result['errors'])
                unit_counts[(ds,result['unit'])].update(result['counts'])
                mapping_file.write(json.dumps({k:v for k,v in result.items() if k not in ['fields','errors','counts']},ensure_ascii=False)+'\n')
                path=result['source_path'];unique.setdefault(path,result)
                if unique[path]['source_hash_expected']!=result['source_hash_expected']:
                    result['errors'].append('inconsistent_source_hash_across_records');g['errors']['inconsistent_source_hash_across_records']+=1
                if result['errors']:
                    error_records+=1
                    audit_issue=dict(dataset=ds,unit=result['unit'],path=path,errors=result['errors'])
                    with (OUT/'source_annotation_audit_issues.jsonl').open('a') as f:f.write(json.dumps(audit_issue)+'\n')
            if offset % 8192 == 0:
                print(f"metadata {min(offset+len(results),len(jobs))}/{len(jobs)} elapsed={time.monotonic()-start:.1f}s",flush=True)
                save_json(OUT/'source_annotation_audit_status.json',dict(stage='metadata_and_normalized_hashes',completed=min(offset+len(results),len(jobs)),total=len(jobs),elapsed_seconds=time.monotonic()-start))
    mapping_file.close()
    audio_errors=[];hash_errors=[];decoded_bytes=0
    def inspect_unique(item):
        path,result=item
        try:
            digest=hashlib.sha256();decoded=0
            with open(path,'rb') as f:
                for chunk in iter(lambda:f.read(4*1024*1024),b''):digest.update(chunk)
            actual_hash=digest.hexdigest()
            with sf.SoundFile(path) as f:
                rate,channels,frames,fmt,subtype=f.samplerate,f.channels,len(f),f.format,f.subtype
                while True:
                    block=f.read(1024*1024,dtype='int16',always_2d=True)
                    if not len(block):break
                    decoded += len(block)
            ok=decoded==frames
            return path,dict(bytes=Path(path).stat().st_size,sha256=actual_hash,format=fmt,
                subtype=subtype,sample_rate=rate,channels=channels,frames=frames,decoded_frames=decoded,
                duration=frames/rate,decode_ok=ok,expected_hash=result['source_hash_expected'])
        except Exception as e:
            return path,dict(error=f'{type(e).__name__}: {e}',decode_ok=False)
    decoded_index={}
    decode_file=(OUT/'source_audio_decode_audit.jsonl').open('w')
    unique_items=list(unique.items())
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for offset in range(0,len(unique),128):
            batch=unique_items[offset:offset+128]
            for path,res in pool.map(inspect_unique,batch):
                decoded_index[path]=res
                decode_file.write(json.dumps(dict(path=path,**res))+'\n')
            if offset%2048==0:
                print(f"full_decode {min(offset+len(batch),len(unique))}/{len(unique)} elapsed={time.monotonic()-start:.1f}s",flush=True)
                save_json(OUT/'source_annotation_audit_status.json',dict(stage='full_source_decode_and_hashes',completed=min(offset+len(batch),len(unique)),total=len(unique),elapsed_seconds=time.monotonic()-start))
    decode_file.close()
    for path,detail in decoded_index.items():
        result=unique[path];ds=result['dataset'];g=per_dataset[ds]
        if 'error' in detail or not detail.get('decode_ok'):audio_errors.append(dict(path=path,**detail))
        expected=detail.get('expected_hash')
        if expected and detail.get('sha256')!=expected:hash_errors.append(dict(path=path,expected=expected,actual=detail.get('sha256')))
        g['formats'].add(detail.get('format','unknown'));g['extensions'].add(Path(path).suffix.lower())
        g['source_paths'][path]=detail.get('bytes',result['source_bytes']);g['source_bytes']+=detail.get('bytes',result['source_bytes'])
        g['mappings'][f"{detail.get('sample_rate')}Hz/{detail.get('channels')}ch"]+=1
    summary={}
    score_mismatches=[]
    globe={r['id']:r['current']['normalized'] for r in map(json.loads,(OUT/'globe_rescored.jsonl').open())}
    for r in load_csv(OUT/'selected_units.csv'):
        key=(r['dataset'],r['id']);c=unit_counts[key]
        if r['dataset']=='GLOBE':
            c={u+'_'+k:globe[r['id']][u]['reference_units' if k=='units' else 'errors'] for u in ['cer','wer'] for k in ['errors','units']}
        if any(int(r[k])!=c[k] for k in ['cer_errors','cer_units','wer_errors','wer_units']):score_mismatches.append(key)
    for ds,g in sorted(per_dataset.items()):
        summary[ds]=dict(units=len(g['units']),audio_records=g['records'],unique_source_files=len(g['source_paths']),
            source_bytes=g['source_bytes'],formats=sorted(g['formats']),extensions=sorted(g['extensions']),
            source_header_profiles=dict(g['mappings']),segments=g['segments'],references=g['references'],
            asr_alignment_status=dict(g['asr_status']),reference_alignment_status=dict(g['ref_status']),
            schema_variants=len(g['schema_variants']),annotation_errors=dict(g['errors']))
        summary[ds]['fields']={k:sorted(v) for k,v in g['fields'].items()}
        summary[ds]['channel_policies']=dict(g['channel_policies'])
    report=dict(updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        status='passed' if not audio_errors and not hash_errors and not error_records and not score_mismatches else 'needs_review',
        selection_sha256=sha(OUT/'selected_units.csv'),selected_units=len(units),processing_records=len(jobs),
        unique_audio_files=len(unique),datasets=summary,full_decode_files=len(decoded_index),
        full_decoded_bytes=sum(x.get('bytes',0) for x in decoded_index.values()),
        audio_decode_errors=audio_errors,audio_hash_mismatches=hash_errors,
        annotation_error_records=error_records,score_mismatches=score_mismatches,
        caveats=['Checks audio file existence, header, full decode frame count, and stored source hash where available.',
          'Checks annotation structure and alignment item ranges against segment/reference duration, not acoustic correctness.',
          'Does not re-run ASR, SED, or aligners.',
          'Source offsets, crop durations and channel indices checked structurally; acoustic correspondence is not human-verified.',
          'Source file hash can differ by alias only if the referenced source record stores a different upstream hash convention.'])
    save_json(OUT/'source_annotation_audit.json',report)
    save_json(OUT/'source_annotation_audit_status.json',dict(stage='finished',audit_status=report['status'],completed=len(unique),total=len(unique),elapsed_seconds=time.monotonic()-start))
    print(json.dumps({k:report[k] for k in ['status','selected_units','processing_records','unique_audio_files','full_decode_files','full_decoded_bytes','datasets','audio_decode_errors','audio_hash_mismatches']},ensure_ascii=False,indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--switch-to-core',action='store_true')
    parser.add_argument('--audit',action='store_true')
    args=parser.parse_args()
    if args.switch_to_core:switch_to_core()
    if args.audit:run_audit()


if __name__=='__main__':main()
