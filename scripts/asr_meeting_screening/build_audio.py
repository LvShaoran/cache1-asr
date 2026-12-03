"""Portable byte-identical review WAV copies; original audio remains untouched."""
import shutil
import wave
from pathlib import Path
from prepare import ROOT,read,save,sha

def main():
    audio=ROOT/'audio';audio.mkdir(exist_ok=True);rows=[]
    for meeting in read(ROOT/'meetings.json'):
        for recording in meeting['recordings']:
            src=Path(recording['normalized_audio']['path']);target=audio/(recording['recording_id']+'.wav')
            if not target.exists():
                shutil.copyfile(src,target)
            assert sha(target)==recording['normalized_audio']['sha256']
            with wave.open(str(target)) as f:
                assert f.getframerate()==16000 and f.getnchannels()==1
                duration=f.getnframes()/f.getframerate()
            rows.append(dict(recording_id=recording['recording_id'],meeting_id=meeting['session_id'],speaker=recording['speaker'],
                             path=str(target.relative_to(ROOT)),sha256=sha(target),duration_seconds=duration,
                             source_path=str(src),source_sha256=recording['normalized_audio']['sha256'],
                             role='byte-identical review copy of full normalized WAV; q0 uses original ASR clips'))
    save(ROOT/'review_audio.json',rows);print('review_audio_files',len(rows),'bytes',sum((ROOT/r['path']).stat().st_size for r in rows))

if __name__=='__main__':main()
