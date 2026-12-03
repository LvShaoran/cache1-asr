import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import moss_experiment as m


class MossTests(unittest.TestCase):
    def test_valid_overlapping_native_output(self):
        m.validate_moss('[0][S01]甲[5][2][S02]乙[3]',[
            dict(start=0,end=5,speaker='S01',text='甲'),dict(start=2,end=3,speaker='S02',text='乙')],6)

    def test_unparsed_tail_is_not_dropped(self):
        with self.assertRaises(ValueError):m.validate_moss('[0][S01]甲[1]BAD',[dict(start=0,end=1,speaker='S01',text='甲')],6)

    def test_out_of_bounds_rejected(self):
        with self.assertRaises(ValueError):m.validate_moss('[0][S01]甲[9]',[dict(start=0,end=9,speaker='S01',text='甲')],6)

    def test_three_way_includes_unmapped_insertions_and_missing_reference(self):
        with tempfile.TemporaryDirectory(dir='/data/lsr/tmp') as tmp:
            root=Path(tmp);base=root/'base';out=root/'moss';oldpath=base/'rows/aishell4';oldpath.mkdir(parents=True)
            def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x))
            save(oldpath/'test_1.json',dict(sample_id='test_1',speaker_id='A',start_sample=0,end_sample=16000,reference_lexical='你好',transcript='你好'))
            for name,folder in [('pyannote',root/'evidence/capacity/aishell4_speaker_turns'),('moss',out)]:
                save(folder/'speaker_mapping.json',{'mapping':{'S01':'A'}})
                if name=='pyannote':
                    save(folder/'rows/p.json',dict(segment_id='p',predicted_speaker='S01',start_sample=0,end_sample=16000,transcript='你好'))
                else:
                    save(folder/'rows/m.json',dict(segment_id='m',predicted_speaker='S02',start_sample=0,end_sample=16000,transcript='啊'))
            with patch.object(m,'ROOT',root),patch.object(m,'OUT',out),patch.object(m.st,'BASE',base),patch.object(m.st,'RID','test'):
                result=m.compare_three()
            scores=result['metrics']['baseline']
            self.assertEqual({x['cer']['reference_units'] for x in scores.values()},{2})
            self.assertEqual(scores['official']['cer']['errors'],0)
            self.assertEqual(scores['pyannote']['cer']['errors'],0)
            self.assertEqual(scores['moss']['cer']['errors'],3)


if __name__=='__main__':unittest.main()
