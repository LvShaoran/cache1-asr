import collections
import gzip
import hashlib
import json
from pathlib import Path,PurePosixPath
import tarfile
import time
from audio_utils import decode,file_sha,select_balanced

ROOT=Path('/data/lsr/dataflow');REG=ROOT/'data_registry/librispeech/candidates_20261101';UP=REG/'upstream'
UP.mkdir(exist_ok=True)
PLAN=json.loads((REG/'sampling_plan.frozen.json').read_text());SEED=PLAN['seed']
ARCHIVE=Path('/data/lsr/.cache/dataflow_downloads/librispeech_2dd4206a/train-clean-100.tar.gz')
sp={r['speaker_id']:r for r in PLAN['selected_speakers']}
def load(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
pilot={r['sample_id']:r for r in load(ROOT/'data_registry/librispeech/pilot_20261029/manifest.jsonl')}
def mapped(p):return p.replace('/data/user/lsr/',str(ROOT)+'/') if p.startswith('/data/user/lsr/') else p
def rows(n):
    for l in (ROOT/'data_registry/librispeech/upstream_metadata'/n).read_text().splitlines():
        if l.strip() and not l.startswith(';'):yield [s.strip() for s in l.split('|')]
chap={r[0]:r for r in rows('CHAPTERS.TXT') if r[3]=='train-clean-100'}
books={r[0]:r for r in rows('BOOKS.TXT')}
def stream_scan(callback):
    count=0;byte_total=0
    with gzip.open(ARCHIVE,'rb') as gz:
        with tarfile.open(fileobj=gz,mode='r|') as tf:
            for m in tf:
                count+=1;byte_total+=m.size
                parts=PurePosixPath(m.name).parts
                assert not m.name.startswith('/') and '..' not in parts and '\\' not in m.name,'Unsafe archive member'
                assert m.isfile() or m.isdir(),'Unexpected link or special member'
                assert 0<=m.size<=64*1024*1024 and byte_total<8_000_000_000 and count<100000
                if m.isfile():callback(m,tf,parts)
        # Read through gzip trailer even when tar ends before the compressed stream.
        while gz.read(1024*1024):pass
    return {'members':count,'regular_member_bytes':byte_total,'gzip_crc_and_trailer_verified':True}

def main():
    started=time.monotonic()
    while not ARCHIVE.exists():
        status=REG/'download_status.json'
        if status.exists() and json.loads(status.read_text()).get('status')=='failed':raise RuntimeError('Archive download failed; retain partials and inspect download_status.json')
        if time.monotonic()-started>3600:raise RuntimeError('Archive not ready within one hour')
        time.sleep(5)
    assert ARCHIVE.stat().st_size==PLAN['archive_bytes'] and file_sha(ARCHIVE)==PLAN['archive_sha256']
    (REG/'processing_status.json').write_text(json.dumps({'status':'scanning_source_metadata','new_qualified_hours_credited':0})+'\n')
    inventory=[];refs={};source_meta={};ref_files={}
    def first(m,tf,parts):
        if len(parts)==2 and parts[0]=='LibriSpeech' and parts[1] in PLAN['metadata_sha256']:
            data=tf.extractfile(m).read();h=hashlib.sha256(data).hexdigest();assert h==PLAN['metadata_sha256'][parts[1]],'Source metadata differs: '+m.name
            source_meta[parts[1]]=h
        if len(parts)!=5 or parts[:2]!=('LibriSpeech','train-clean-100') or parts[2] not in sp:return
        sid,cid,name=parts[2:];assert cid in chap and chap[cid][1]==sid
        if name.endswith('.flac'):
            header=tf.extractfile(m).read(42)
            assert header[:4]==b'fLaC' and (header[4]&127)==0 and int.from_bytes(header[5:8],'big')==34
            n=int.from_bytes(header[18:26],'big');rate=n>>44;channels=((n>>41)&7)+1;bits=((n>>36)&31)+1;frames=n&((1<<36)-1)
            assert rate==16000 and channels==1 and bits==16 and frames>0
            inventory.append({'sample_id':name[:-5],'speaker_id':sid,'chapter_id':cid,'book_id':chap[cid][5],'duration_seconds':frames/rate,'source_member':m.name,'source_bytes':m.size})
        elif name.endswith('.trans.txt'):
            data=tf.extractfile(m).read();p=UP/sid/cid/name;p.parent.mkdir(parents=True,exist_ok=True)
            if p.exists():assert p.read_bytes()==data
            else:p.write_bytes(data)
            ref_files[(sid,cid)]={'path':str(p),'sha256':hashlib.sha256(data).hexdigest(),'source_member':m.name}
            for line in data.decode().splitlines():
                sample,text=line.split(maxsplit=1);assert sample not in refs;refs[sample]=text
    scan=stream_scan(first)
    assert source_meta==PLAN['metadata_sha256'],'Missing source metadata'
    assert all(r['sample_id'] in refs for r in inventory),'Audio has no source reference'
    selected=select_balanced(inventory,list(sp),56160,SEED,set(pilot))
    for r in selected:
        sid=r['speaker_id'];s=sp[sid];old=pilot.get(r['sample_id']);ref=ref_files[(sid,r['chapter_id'])]
        if old:assert old['reference']==refs[r['sample_id']] and old['duration_seconds']==r['duration_seconds']
        r.update({'source_id':'en01','dataset':'librispeech','language':'en','official_split':'train-clean-100','source_repo':PLAN['source_repo'],'source_revision':PLAN['revision'],'source_gender':s['source_gender'],'source_age':'unknown','group_id':s['group_id'],'collection_role':s['collection_role'],'reference_original':refs[r['sample_id']],'reviewed_text':None,'transcript_review_status':'approximate_correspondence_confirmed' if old else 'not_reviewed','audio_review_status':'accepted_pilot' if old else 'not_reviewed','reused_pilot':bool(old),'source_transcript_path':ref['path'],'source_transcript_sha256':ref['sha256'],'source_transcript_member':ref['source_member'],'source_word_timestamps':None,'asr_status':'not_run','alignment_status':'not_run','final_qualified_hours_credited':0})
        r['audio_path']=mapped(old['audio_path']) if old else str(ROOT/'datasets/librispeech/candidates_20261101'/s['collection_role']/sid/r['chapter_id']/(r['sample_id']+'.flac'))
        if old:r['review_evidence']=str(ROOT/'data_registry/librispeech/pilot_20261029/manual_review_confirmation.json')
    frozen=REG/'selection.frozen.jsonl';data=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected)
    if frozen.exists():assert frozen.read_text()==data,'Changed frozen selection'
    else:frozen.write_text(data)
    print(json.dumps({'selected':len(selected),'seconds':sum(r['duration_seconds'] for r in selected),'speaker_pool_samples':len(inventory),'archive_scan':scan}),flush=True)
    wanted={r['source_member']:r for r in selected};seen=set();native_hashes={}
    def second(m,tf,parts):
        if m.name not in wanted:return
        r=wanted[m.name];p=Path(r['audio_path']);seen.add(m.name)
        if p.exists():
            h=hashlib.sha256();f=tf.extractfile(m)
            for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
            assert h.hexdigest()==file_sha(p),'Existing audio differs from pinned archive'
        else:
            assert not r['reused_pilot'],'Previously reviewed pilot missing'
            p.parent.mkdir(parents=True,exist_ok=True);part=Path(str(p)+'.part');h=hashlib.sha256()
            with part.open('wb') as out:
                f=tf.extractfile(m)
                for b in iter(lambda:f.read(1024*1024),b''):out.write(b);h.update(b)
            assert part.stat().st_size==r['source_bytes'];part.replace(p)
        native_hashes[r['sample_id']]=h.hexdigest()
    second_scan=stream_scan(second);assert seen==set(wanted)
    pcm=collections.defaultdict(list);results=[]
    for i,r in enumerate(selected):
        d=decode(r['audio_path']);assert d['duration_seconds']==r['duration_seconds'] and d['audio_sha256']==native_hashes[r['sample_id']]
        if r['reused_pilot']:assert d['audio_sha256']==pilot[r['sample_id']]['audio_sha256']
        r.update(d);results.append(r);pcm[d['decoded_pcm16le_sha256']].append(r['sample_id'])
        if i%1000==0:print(json.dumps({'decoded':i,'total':len(selected)}),flush=True)
    dup={k:v for k,v in pcm.items() if len(v)>1};assert not dup,'PCM duplicates need counting review'
    for field in ['speaker_id','book_id','group_id']:
        a={r[field] for r in results if r['collection_role']=='development'};b={r[field] for r in results if r['collection_role']=='sealed_holdout'};assert not a&b,'Development/holdout overlap: '+field
    (REG/'manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results))
    for role in ['development','sealed_holdout']:(REG/('manifest.'+role+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results if r['collection_role']==role))
    summary={'status':'candidate_quota_acquired_and_integrity_verified','dataset':'librispeech','samples':len(results),'candidate_seconds':sum(r['duration_seconds'] for r in results),'candidate_hours':sum(r['duration_seconds'] for r in results)/3600,'speakers':len(sp),'books':len({r['book_id'] for r in results}),'chapters':len({r['chapter_id'] for r in results}),'groups':len({r['group_id'] for r in results}),'source_gender_counts':dict(collections.Counter(r['source_gender'] for r in sp.values())),'role_seconds':{role:sum(r['duration_seconds'] for r in results if r['collection_role']==role) for role in ['development','sealed_holdout']},'reused_pilot_samples':len(pilot),'new_samples':len(results)-len(pilot),'native_bytes':sum(r['source_bytes'] for r in results),'full_decode_passed':len(results),'archive_sha256':PLAN['archive_sha256'],'archive_bytes':ARCHIVE.stat().st_size,'official_md5':json.loads((REG/'download_status.json').read_text())['official_md5'],'gzip_tar_scan':second_scan,'source_metadata_hashes_match':source_meta,'pcm_duplicate_groups':len(dup),'holdout_speaker_book_group_overlap':0,'new_qualified_hours_credited':0,'asr_run':False,'alignment_run':False,'new_manual_review_completed':False,'selection_sha256':file_sha(frozen),'plan_sha256':file_sha(REG/'sampling_plan.frozen.json'),'completed_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    (REG/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');(REG/'processing_status.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        (REG/'processing_status.json').write_text(json.dumps({'status':'failed','error':str(e),'new_qualified_hours_credited':0},indent=2)+'\n');raise
