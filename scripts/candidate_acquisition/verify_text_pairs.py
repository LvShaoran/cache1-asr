"""Standalone CPU replay of exported ASR/reference text scores and mappings."""
import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def lines(p):
    with Path(p).open() as f:
        for line in f:yield json.loads(line)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();base=args.root.resolve()
    sys.path.insert(0,str(base/'reproducibility/scoring'))
    from dataflow.utils.speech.benchmark import metric_counts
    import jieba
    tokenizer=jieba.Tokenizer()
    # Keep jieba's derived cache inside the explicitly selected export directory.
    tokenizer.tmp_dir=str(base/'internal');tokenizer.initialize()
    assert sha(Path(jieba.__file__).parent/'dict.txt')==json.loads((base/'reproducibility/environment.json').read_text())['jieba_dict_sha256']
    units={r['unit_id']:r for r in lines(base/'units.jsonl')}
    audio={r['audio_id']:r for r in lines(base/'audio_manifest.jsonl')}
    cfg=json.loads((base/'processing_configs.json').read_text())
    expected=json.loads((base/'export_summary.json').read_text())
    totals=defaultdict(Counter);ids=set();audio_seen=set();blocks_seen=0
    by_dataset=defaultdict(Counter);by_language=defaultdict(Counter)
    segments=references=0
    banned={'speaker_id','target_speaker','client_id','source_tier','diarization','asr_alignment','reference_alignment','sed','audio_path','record_path'}
    def keys_ok(v):
        if isinstance(v,dict):
            assert not banned.intersection(v)
            for x in v.values():keys_ok(x)
        elif isinstance(v,list):
            for x in v:keys_ok(x)
    for i,r in enumerate(lines(base/'asr.jsonl'),1):
        keys_ok(r)
        assert r['schema_version']=='source-asr-reference-v1'
        assert r['record_id'] not in ids;ids.add(r['record_id'])
        unit=units[r['unit_id']]
        assert r['dataset']==unit['dataset'] and r['language']==unit['language']
        assert r['config_id'] in cfg
        a=r['audio'];assert a==audio[a['audio_id']];audio_seen.add(a['audio_id'])
        assert not Path(a['path']).is_absolute() and '..' not in Path(a['path']).parts
        p=r['preprocessing'];origin=p['source_start_sample']/a['sample_rate']
        assert p['source_sample_rate']==a['sample_rate'] and p['normalized_sample_rate']==16000
        assert 0<=p['source_start_sample']<p['source_end_sample']<=a['frames']
        if p['channel_operation']=='select_channel':assert 0<=p['channel_index']<a['channels']
        else:assert p['channel_operation'] in ['mono','ffmpeg_downmix'] and p['channel_index'] is None
        def check_range(x):
            lo,hi=x['start_sample'],x['end_sample']
            assert isinstance(lo,int) and isinstance(hi,int) and 0<=lo<=hi<=p['normalized_frames']
            assert math.isclose(x['start_seconds'],origin+lo/16000,abs_tol=1e-9)
            assert math.isclose(x['end_seconds'],origin+hi/16000,abs_tol=1e-9)
            assert x['end_seconds']<=a['frames']/a['sample_rate']+.08
        ss={x['segment_id']:x for x in r['segments']};rr={x['reference_id']:x for x in r['references']}
        assert len(ss)==len(r['segments']) and len(rr)==len(r['references'])
        for x in r['segments']+r['references']:check_range(x)
        seen_s=[];seen_r=[]
        for block in r['scoring_blocks']:
            check_range(block)
            seen_s.extend(block['segment_ids']);seen_r.extend(block['reference_ids'])
            hypothesis=' '.join(ss[x]['transcript'] for x in block['segment_ids'])
            reference=' '.join(rr[x]['text'] for x in block['reference_ids'])
            actual=metric_counts(reference,hypothesis,r['language'],True,tokenizer)
            for u in ['cer','wer']:
                for k,v in block['counts'][u].items():assert actual[u][k]==v,(r['record_id'],block['block_id'],u,k)
                errors=actual[u]['errors'];denom=actual[u]['reference_units']
                for count in [totals[r['unit_id']],by_dataset[r['dataset']],by_language[r['language']]]:
                    count[u+'_errors']+=errors;count[u+'_units']+=denom
            blocks_seen+=1
        assert sorted(seen_s)==sorted(ss) and sorted(seen_r)==sorted(rr)
        # Empty block collections still account for a selected unit.
        totals[r['unit_id']]
        segments+=len(ss);references+=len(rr)
        if i%25000==0:print(f'verified {i} records; {blocks_seen} text score blocks',flush=True)
    assert len(ids)==expected['records'] and set(totals)==set(units) and audio_seen==set(audio)
    for uid,c in totals.items():
        assert dict(c)==units[uid]['counts'],uid
    total=Counter()
    for c in totals.values():total.update(c)
    def rates(c):
        return {u:dict(errors=c[u+'_errors'],reference_units=c[u+'_units'],rate=c[u+'_errors']/c[u+'_units']) for u in ['cer','wer']}
    result=dict(status='passed',records=i,units=len(units),audio_ids=len(audio),asr_segments=segments,references=references,
                text_score_blocks_recomputed=blocks_seen,selected_hours=sum(x['selected_seconds'] for x in units.values())/3600,
                overall=rates(total),by_dataset={k:rates(v) for k,v in by_dataset.items()},by_language={k:rates(v) for k,v in by_language.items()},
                asr_jsonl_sha256=sha(base/'asr.jsonl'),checks=['unique IDs','audio links','source time/channel mapping','reference and ASR block membership','all text CER/WER counts recomputed','per-unit original counts reconciled','no speaker/diarization/SED/aligner fields'],
                limitations=['Not a human transcript audit','Source audio hashes/full decode reused from previous audit; audio not included yet','Model rerun is not claimed bit-identical'])
    out=args.output or base/'verification.json'
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','records','selected_hours','overall']},ensure_ascii=False))


if __name__=='__main__':main()
