"""Read-only audio validation through the installed system libsndfile, no package installs."""
import ctypes as ct
import ctypes.util
import hashlib
from pathlib import Path
import sys

class Info(ct.Structure):
    _fields_=[('frames',ct.c_int64),('samplerate',ct.c_int),('channels',ct.c_int),('format',ct.c_int),('sections',ct.c_int),('seekable',ct.c_int)]
lib=ct.CDLL(ct.util.find_library('sndfile'))
lib.sf_open.argtypes=[ct.c_char_p,ct.c_int,ct.POINTER(Info)];lib.sf_open.restype=ct.c_void_p
lib.sf_readf_short.argtypes=[ct.c_void_p,ct.POINTER(ct.c_short),ct.c_int64];lib.sf_readf_short.restype=ct.c_int64
lib.sf_error.argtypes=[ct.c_void_p];lib.sf_error.restype=ct.c_int
lib.sf_close.argtypes=[ct.c_void_p];lib.sf_close.restype=ct.c_int

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def decode(path):
    info=Info();handle=lib.sf_open(str(path).encode(),0x10,ct.byref(info))
    if not handle:raise ValueError('Cannot decode '+str(path))
    try:
        assert info.channels==1 and info.samplerate==16000 and info.frames>0,(str(path),info.channels,info.samplerate,info.frames)
        buf=(ct.c_short*16384)();h=hashlib.sha256();count=0
        while True:
            n=lib.sf_readf_short(handle,buf,16384)
            if not n:break
            assert n>0
            b=ct.string_at(buf,n*2)
            if sys.byteorder!='little':
                import array
                a=array.array('h');a.frombytes(b);a.byteswap();b=a.tobytes()
            h.update(b);count+=n
        assert lib.sf_error(handle)==0 and count==info.frames,(str(path),count,info.frames)
        return {'duration_seconds':count/info.samplerate,'frames':count,'sample_rate':info.samplerate,'channels':info.channels,'decoded_pcm16le_sha256':h.hexdigest(),'full_decode_passed':True,'audio_sha256':file_sha(path)}
    finally:lib.sf_close(handle)

def select_balanced(rows,speakers,target,seed,pilot_ids):
    """Duration-only seeded per-speaker quota and deterministic round-robin residual."""
    def rank(key):return hashlib.sha256((seed+':'+key).encode()).hexdigest()
    quota=target/len(speakers);chosen=[];remaining={};totals={}
    for sid in speakers:
        pool=sorted([r for r in rows if r['speaker_id']==sid],key=lambda r:rank('utterance:'+r['sample_id']))
        ids={r['sample_id'] for r in pool}
        pinned=[r for r in pool if r['sample_id'] in pilot_ids]
        total=sum(r['duration_seconds'] for r in pinned);chosen+=pinned;rest=[]
        for r in pool:
            if r['sample_id'] in pilot_ids:continue
            if total+r['duration_seconds']<=quota:chosen.append(r);total+=r['duration_seconds']
            else:rest.append(r)
        remaining[sid]=rest;totals[sid]=total
    total=sum(totals.values())
    while total<target:
        progress=False
        for sid in sorted(speakers,key=lambda s:rank('residual:'+s)):
            if remaining[sid]:
                r=remaining[sid].pop(0);chosen.append(r);total+=r['duration_seconds'];progress=True
                if total>=target:break
        if not progress:raise RuntimeError('Insufficient duration in frozen speaker pool')
    assert pilot_ids<=set(r['sample_id'] for r in chosen),'Missing previously reviewed pilot IDs'
    assert len({r['sample_id'] for r in chosen})==len(chosen)
    return sorted(chosen,key=lambda r:r['sample_id'])
