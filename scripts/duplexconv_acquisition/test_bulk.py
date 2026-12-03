import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

import bulk


class BulkTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir='/data/lsr/tmp',prefix='duplex-bulk-test-')
        self.root=Path(self.tmp.name)

    def tearDown(self):self.tmp.cleanup()

    def test_timeline_not_channel_sum_and_pcm_duplicates(self):
        wave=np.column_stack([np.arange(16000)%5000,-np.arange(16000)%4000]).astype('int16')
        a=self.root/'a.wav';b=self.root/'b.wav';c=self.root/'c.wav'
        sf.write(a,wave,16000,subtype='PCM_16');sf.write(b,wave,16000,subtype='PCM_16')
        sf.write(c,wave[:,::-1],16000,subtype='PCM_16')
        self.assertEqual(sf.info(a).frames/sf.info(a).samplerate,1)
        self.assertEqual(bulk.pcm_identity(a),bulk.pcm_identity(b))
        self.assertNotEqual(bulk.pcm_identity(a),bulk.pcm_identity(c))

    def test_annotation_preserves_empty_and_overlap(self):
        info=dict(fs=16000,nTrack=2,asr=[[
            dict(startInMs=0,endInMs=800,txt='',labels={'txt':'不能覆盖空串'})],
            [dict(startInMs=300,endInMs=1000,labels={'txt':'重叠'})]])
        self.assertEqual(bulk.validate_annotation(info,16000,16000,2),2)
        info['asr'][1][0]['endInMs']=1001
        with self.assertRaisesRegex(ValueError,'outside'):bulk.validate_annotation(info,16000,16000,2)

    def test_missing_text_is_not_silence(self):
        info=dict(fs=16000,nTrack=1,asr=[[dict(startInMs=0,endInMs=1000)]])
        with self.assertRaises(ValueError):bulk.validate_annotation(info,16000,16000,1)

    def test_script_screen_is_flag_only(self):
        self.assertEqual(bulk.script_flags('没有，OK'),[])
        self.assertEqual(bulk.script_flags('왜요?'),['hangul_output_check_language'])
        self.assertEqual(bulk.script_flags('カタカナ'),['kana_output_check_language'])

    def test_resume_validates_range_and_full_digest(self):
        raw=b'0123456789';data=self.root/'data';out=self.root/'out'
        (data/'archives').mkdir(parents=True);(out/'downloads').mkdir(parents=True)
        (data/'archives/a.tar.part').write_bytes(raw[:4])
        source=dict(path='Edu/a.tar',size=len(raw),lfs={'oid':bulk.hashlib.sha256(raw).hexdigest()})
        class Response:
            status_code=206;headers={'Content-Range':'bytes 4-9/10'}
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def iter_content(self,*args):yield raw[4:]
        with patch.object(bulk,'DATA',data),patch.object(bulk,'OUT',out),patch.object(bulk,'ensure_disk'),patch.object(bulk.requests,'get',return_value=Response()) as get:
            result=bulk.download_archive(source,'Edu')
            self.assertEqual(result.read_bytes(),raw)
            self.assertEqual(get.call_args.kwargs['headers']['Range'],'bytes=4-9')
            bulk.download_archive(source,'Edu')
            self.assertEqual(get.call_count,1)

    def test_completed_outputs_cannot_silently_change(self):
        sid='Edu--000001';directory=self.root/'samples'/sid
        (directory/'evaluation').mkdir(parents=True)
        (directory/'summary.json').write_text('{}')
        (directory/'evaluation/verification.json').write_text('{}')
        bulk.save(directory/'done.json',dict(files={'summary.json':bulk.file_hash(directory/'summary.json')},verification_sha256=bulk.file_hash(directory/'evaluation/verification.json')))
        with patch.object(bulk,'OUT',self.root):
            self.assertTrue(bulk.valid_done(sid))
            (directory/'summary.json').write_text('{"changed":true}')
            with self.assertRaisesRegex(RuntimeError,'changed'):bulk.valid_done(sid)


if __name__=='__main__':unittest.main()
