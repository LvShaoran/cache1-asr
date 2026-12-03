"""Use validated character/time maps, otherwise listen to the complete sample."""
import hashlib
import math
from pathlib import Path


def inspect_audio(path, max_seconds):
    import soundfile as sf
    p=Path(path).expanduser().resolve()
    info=sf.info(str(p))
    if info.frames <= 0 or info.samplerate <= 0 or info.channels != 1:
        raise ValueError('Require nonempty mono audio; explicitly select the evaluation channel upstream')
    duration=info.frames/info.samplerate
    if duration > max_seconds:
        raise ValueError('Audio exceeds max_audio_seconds; supply bounded evaluation units, not silently truncated audio')
    sha=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):sha.update(block)
    # Full decode, bounded by the configured sample length. Reject NaN/Inf.
    import numpy as np
    with sf.SoundFile(str(p)) as f:
        frames=0
        for block in f.blocks(blocksize=65536):
            if not np.isfinite(block).all():raise ValueError('Non-finite audio')
            frames+=len(block)
        if frames != info.frames:raise ValueError('Truncated audio')
    return dict(path=str(p),sha256=sha.hexdigest(),duration_sec=duration,sample_rate=info.samplerate,frames=info.frames)


def validate_alignment(items, text, duration):
    if not isinstance(items,list):raise ValueError('Alignment must be a list')
    previous_char=previous_time=0
    for item in items:
        a,b=item['char_range'];x,y=item['time_range_sec']
        if (any(type(v) is not int for v in (a,b)) or not 0 <= a < b <= len(text) or a < previous_char
            or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in (x,y))
            or not 0 <= x < y <= duration+1e-6 or x < previous_time or item.get('text') != text[a:b]):
            raise ValueError('Invalid character/time alignment')
        previous_char=b;previous_time=x
    return items


def locate(span, alignments, duration, padding):
    intervals=[];unanchored=[]
    for side in ('reference','hypothesis'):
        a,b=span[side+'_char_range'];items=alignments.get(side,[])
        hits=[i for i in items if i['char_range'][0] < b and i['char_range'][1] > a]
        covered=set(n for i in hits for n in range(max(a,i['char_range'][0]),min(b,i['char_range'][1])))
        if a < b:
            if len(covered) != b-a:unanchored.append(side)
            else:intervals.extend(i['time_range_sec'] for i in hits)
        else:
            left=[i for i in items if i['char_range'][1] <= a]
            right=[i for i in items if i['char_range'][0] >= a]
            if left and right:intervals.append([left[-1]['time_range_sec'][0],right[0]['time_range_sec'][1]])
    if unanchored or not intervals:
        return dict(audio_time_range_sec=[0.0,duration],timestamp_source='FULL_SAMPLE_FALLBACK',
                    localization_status='UNCERTAIN',localization_reason='Incomplete character/time coverage')
    return dict(audio_time_range_sec=[max(0,min(i[0] for i in intervals)-padding),min(duration,max(i[1] for i in intervals)+padding)],
                timestamp_source='FORCED_ALIGNMENT',localization_status='ESTIMATED',
                localization_reason='Union of reference/hypothesis anchors; alignment is not truth evidence')


def clip(audio, interval, folder):
    import soundfile as sf
    sr=audio['sample_rate'];a=max(0,int(math.floor(interval[0]*sr)));b=min(audio['frames'],int(math.ceil(interval[1]*sr)))
    if a==0 and b==audio['frames']:return audio['path'],[0.0,audio['duration_sec']]
    key=hashlib.sha256(f"{audio['sha256']}:{a}:{b}:pcm16-v1".encode()).hexdigest()
    path=Path(folder)/(key+'.wav');path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with sf.SoundFile(audio['path']) as f:f.seek(a);data=f.read(b-a,dtype='float32')
        from .persistence import atomic_audio
        atomic_audio(path,data,sr)
    return str(path),[a/sr,b/sr]
