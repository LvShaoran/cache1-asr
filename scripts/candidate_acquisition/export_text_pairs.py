"""Export the frozen core as source-audio + ASR/reference JSONL; no inference/audio writes."""
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/data/lsr/dataflow')
BASE = ROOT/'evidence/capacity/production_1000h/composition/coverage_delivery'
OUT = BASE/'text_pair_export'
FIELDS = ('substitutions', 'deletions', 'insertions', 'errors', 'reference_units')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def ident(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def lines(p):
    with Path(p).open() as f:
        for line in f:
            yield json.loads(line)


def save(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def write(f, obj):
    f.write(json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)+'\n')


def main():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'asr.jsonl').exists(), 'Do not overwrite an existing export'
    (OUT/'internal').mkdir(exist_ok=True)
    (OUT/'examples').mkdir(exist_ok=True)
    selected = list(csv.DictReader((BASE/'selected_units.csv').open(encoding='utf-8-sig')))
    units = {(r['dataset'], r['id']): r for r in selected}
    audit = json.loads((BASE/'source_audit_verification.json').read_text())
    assert sha(BASE/'selected_units.csv') == audit['selection_sha256']
    assert sha(BASE/'source_annotation_mapping.jsonl') == audit['evidence_hashes']['source_annotation_mapping.jsonl']
    scores = {r['id']: r['current'] for r in lines(BASE/'globe_rescored.jsonl')}
    totals = defaultdict(lambda: Counter())
    configs, manifest_cache, audio_index, examples = {}, {}, {}, {}
    source_paths = {}
    stats = Counter()
    dataset_stats = defaultdict(Counter)

    def config_for(mapping):
        path = Path(mapping['record_path']).parent.parent/'manifest.json'
        if mapping['dataset'] == 'GLOBE':
            path = ROOT/'data_registry/globe/processing_20261029/protocol.json'
        if str(path) in manifest_cache:
            return manifest_cache[str(path)]
        raw = json.loads(path.read_text())
        if mapping['dataset'] == 'GLOBE':
            cfg = dict(pipeline='globe_operator_batch_20261029', asr={'model_name':'Qwen3-ASR-1.7B','language':'en'},
                       retry=None, segmentation='upstream_clip_no_recut', sed_used=False,
                       scoring='rescored_current_normalized_rules', source_protocol_sha256=sha(path),
                       operator_sha256=raw['operator_sha256'])
        else:
            c = raw['config']
            cfg = {k:c[k] for k in ['version','pause_rules','vad_backend','scoring','scoring_scope','retry_trigger','short_audio_transport'] if k in c}
            cfg['sed_used'] = c.get('sed') is not None
            for key in ['asr', 'retry']:
                obj = c.get(key)
                cfg[key] = None if obj is None else {k:v for k,v in obj.items() if k in ['adapter','revision','language','repetition_penalty']}
                if obj and obj.get('model_name'):
                    cfg[key]['model_name'] = Path(obj['model_name']).name
            cfg['packages'] = raw.get('packages', {})
            cfg['code_sha256'] = {str(Path(k)).split('/dataflow/',1)[-1] if '/dataflow/' in k else Path(k).name:v
                                   for k,v in raw.get('code_sha256',{}).items()}
        cfg['normalization'] = {'sample_rate':16000,'channels':1,'codec':'pcm_s16le','backend':'ffmpeg',
                                'channel_policy':'explicit_per_record_in_preprocessing'}
        cid = ident(cfg)
        configs[cid] = cfg
        manifest_cache[str(path)] = cid
        return cid

    tmp = OUT/'asr.jsonl.partial'
    with tmp.open('w') as output, (OUT/'internal/record_provenance.jsonl').open('w') as provenance, (OUT/'review_required.jsonl').open('w') as review:
        for i,m in enumerate(lines(BASE/'source_annotation_mapping.jsonl'),1):
            ds,key = m['dataset'],(m['dataset'],m['unit'])
            assert key in units
            raw_bytes = Path(m['record_path']).read_bytes()
            assert hashlib.sha256(raw_bytes).hexdigest() == m['record_sha256'], m['record_path']
            r = json.loads(raw_bytes)
            uid = ident('unit',*key)
            rid = ident('record',*key,m['record_sha256'])
            aid = ident('source_audio',ds,m['source_hash_expected'])
            relative_audio = f'audio/{ds}/{aid}{Path(m["source_path"]).suffix.lower()}'
            source_paths[aid] = m['source_path']
            audio = dict(audio_id=aid,path=relative_audio,sha256=m['source_hash_expected'],
                         sample_rate=m['sample_rate'],channels=m['channels'],frames=m['frames'],
                         format=m['format'],subtype=m['subtype'])
            if aid in audio_index:
                assert audio_index[aid] == audio
            else:
                assert Path(m['source_path']).stat().st_size == m['source_bytes']
                audio_index[aid] = audio
            frames = m['normalized_frames']
            src = r.get('source_record',r)
            origin_sample = src.get('source_start_sample',0) if ds=='DuplexConv' else 0
            end_sample = src['source_end_sample'] if ds=='DuplexConv' else m['frames']
            assert abs(origin_sample/m['sample_rate']-m['offset_seconds']) < 1e-8
            channel = int(m['channel_policy'].split('_')[1]) if m['channel_policy'].startswith('channel_') else None
            operation = 'select_channel' if channel is not None else 'ffmpeg_downmix' if m['channel_policy']=='downmix' else 'mono'
            norm_hash = r.get('normalized_audio',{}).get('sha256', r.get('normalized_audio_sha256'))
            prep = dict(channel_operation=operation,channel_index=channel,
                        source_start_sample=origin_sample,source_end_sample=end_sample,
                        source_sample_rate=m['sample_rate'],normalized_sample_rate=16000,
                        normalized_frames=frames,normalized_wav_sha256=norm_hash,
                        operation_order=['select_channel_or_downmix','source_crop','normalize_16k_pcm16','segment_crop'])
            # Source samples are exact crop coordinates; ASR/ref timestamps below are
            # normalized recording coordinates and their mapped source timeline.
            def interval(x):
                a,b=x['start_sample'],x['end_sample']
                assert 0 <= a <= b <= frames
                return dict(start_sample=a,end_sample=b,
                            start_seconds=origin_sample/m['sample_rate']+a/16000,
                            end_seconds=origin_sample/m['sample_rate']+b/16000)
            if ds == 'GLOBE':
                refs=[dict(id='reference',text=r['reference'],start_sample=0,end_sample=frames)]
                segs=[dict(id='segment',transcript=r['transcript'],start_sample=0,end_sample=frames)]
                blocks=[dict(id='block',start_sample=0,end_sample=frames,reference_ids=['reference'],segment_ids=['segment'],
                             text=r['reference'],transcript=r['transcript'],scores=scores[m['unit']])]
            else:
                segs,refs,blocks = r['segments'],r['references'],r['blocks']
            sm={x['id']:f's{j:06d}' for j,x in enumerate(segs)}
            rm={x['id']:f'r{j:06d}' for j,x in enumerate(refs)}
            assert len(sm)==len(segs) and len(rm)==len(refs)
            if not segs:
                write(review,dict(record_id=rid,dataset=ds,segment_id=None,reason='no_asr_segments'))
                stats['no_asr_records']+=1
            os,orf,ob=[],[],[]
            for x in segs:
                status='needs_review' if x.get('selected_flagged') else 'empty_transcript' if not x['transcript'].strip() else 'not_human_verified'
                entry=dict(segment_id=sm[x['id']],**interval(x),transcript=x['transcript'],
                           retry_triggered=x.get('retry_triggered'),text_status=status)
                os.append(entry)
                if status!='not_human_verified':
                    write(review,dict(record_id=rid,dataset=ds,segment_id=entry['segment_id'],reason=status))
                stats[status]+=1
            for x in refs:
                entry=dict(reference_id=rm[x['id']],**interval(x),text=x['text'])
                if 'source_text' in x:entry['source_text']=x['source_text']
                if 'reference_uncertain' in x:entry['source_uncertain']=x['reference_uncertain']
                # Preserve upstream reference seconds separately from sample-rounded bounds.
                if 'start_seconds' in x:
                    entry['reference_input_start_seconds']=x['start_seconds']
                    entry['reference_input_end_seconds']=x['end_seconds']
                orf.append(entry)
            for j,x in enumerate(blocks):
                si=[sm[t] for t in x['segment_ids']];ri=[rm[t] for t in x['reference_ids']]
                assert x['text']==' '.join(refs[int(t[1:])]['text'] for t in ri)
                assert x['transcript']==' '.join(segs[int(t[1:])]['transcript'] for t in si)
                counts={u:{k:x['scores']['normalized'][u][k] for k in FIELDS} for u in ['cer','wer']}
                for u,c in counts.items():
                    assert c['errors']==c['substitutions']+c['deletions']+c['insertions']
                    totals[key][u+'_errors']+=c['errors'];totals[key][u+'_units']+=c['reference_units']
                ob.append(dict(block_id=f'b{j:06d}',**interval(x),segment_ids=si,reference_ids=ri,
                               counts=counts,metric_scope='full_reference_including_no_asr_blocks'))
            row=dict(schema_version='source-asr-reference-v1',record_id=rid,unit_id=uid,dataset=ds,
                     language=units[key]['language'],scene=units[key]['scene'],audio=audio,
                     preprocessing=prep,time_base={'samples':'normalized_input_16k','seconds':'source_audio','interval':'half_open'},
                     config_id=config_for(m),reference_origin='machine_generated' if ds=='Emilia' else 'machine_assisted' if ds=='DuplexConv' else 'upstream_reference',
                     segments=os,references=orf,scoring_blocks=ob)
            write(output,row)
            write(provenance,dict(record_id=rid,original_unit=m['unit'],record_path=m['record_path'],
                                  record_sha256=m['record_sha256'],normalized_path=m['normalized_path'],
                                  original_segment_ids=list(sm),original_reference_ids=list(rm)))
            dataset_stats[ds]['records']+=1;dataset_stats[ds]['segments']+=len(os);dataset_stats[ds]['references']+=len(orf)
            if ds not in examples or len(json.dumps(row))<len(json.dumps(examples[ds])):
                if os and orf:examples[ds]=row
            if i%25000==0:
                save(OUT/'status.json',dict(stage='export',records=i,dataset=ds))
                print(f'exported {i} records ({ds})',flush=True)
    assert set(totals)==set(units)
    for key,counts in totals.items():
        assert all(counts[k]==int(units[key][k]) for k in ['cer_errors','cer_units','wer_errors','wer_units']),key
    assert i==audit['annotation_processing_records']
    tmp.replace(OUT/'asr.jsonl')
    with (OUT/'audio_manifest.jsonl').open('w') as f, (OUT/'internal/audio_locations.jsonl').open('w') as loc:
        for aid,a in sorted(audio_index.items()):
            write(f,a);write(loc,dict(audio_id=aid,local_path=source_paths[aid]))
    with (OUT/'units.jsonl').open('w') as f:
        for key,u in sorted(units.items()):
            write(f,dict(unit_id=ident('unit',*key),dataset=key[0],language=u['language'],scene=u['scene'],
                         selected_seconds=float(u['seconds']),counts=dict(totals[key])))
    for ds,r in examples.items():save(OUT/'examples'/f'{ds}.json',r)
    save(OUT/'processing_configs.json',configs)
    save(OUT/'export_summary.json',dict(status='exported_pending_independent_verification',records=i,units=len(units),
         unique_audio_ids=len(audio_index),source_unique_files=audit['audio_checks']['unique_source_files'],
         selected_hours=sum(float(u['seconds']) for u in selected)/3600,statistics=dict(stats),by_dataset=dict(dataset_stats),
         selection_sha256=sha(BASE/'selected_units.csv'),input_mapping_sha256=sha(BASE/'source_annotation_mapping.jsonl'),
         audio_validation='reuse_full_decode_and_hash_audit_plus_current_file_size; not redecoded_this_export',
         no_new_exclusions=True,audio_files_copied=False,model_requests=0))
    shutil.copy2(__file__,OUT/'internal/export_text_pairs.py')
    print('Export complete',flush=True)


if __name__=='__main__':main()
