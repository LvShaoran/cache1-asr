import unittest
import numpy as np
from resegment import boundaries, common_blocks, reference_parts, metric


class ResegmentationTests(unittest.TestCase):
    def test_full_audio_partition_even_without_vad(self):
        wave=np.zeros(61*16000,dtype=np.float32)
        cuts,_=boundaries(wave,[],{'diarization':{'segments':[]},'sed_events':[]})
        self.assertEqual(cuts[0],0)
        self.assertEqual(cuts[-1],len(wave))
        self.assertTrue(all(0<b-a<=25*16000 for a,b in zip(cuts,cuts[1:])))
        self.assertEqual(sum(b-a for a,b in zip(cuts,cuts[1:])),len(wave))

    def test_common_blocks_never_split_source(self):
        rows=[{'start_sample':1,'end_sample':6},{'start_sample':5,'end_sample':8},{'start_sample':10,'end_sample':12}]
        self.assertEqual(common_blocks([0,3,6,9,12],rows),[(0,9),(9,12)])

    def test_projection_assigns_boundary_token_once(self):
        rows=[{'sample_id':'a','speaker_id':'x','start_sample':0,'reference_lexical':'你好',
               'reference_alignment':[{'text':'你','start_seconds':.5,'end_seconds':.5},
                                      {'text':'好','start_seconds':1,'end_seconds':1}]}]
        p=reference_parts([0,16000,32000],rows)
        self.assertEqual([v['text'] for v in p[0]],['你'])
        self.assertEqual([v['text'] for v in p[1]],['好'])

    def test_missing_reference_text_is_not_silently_dropped(self):
        with self.assertRaises(ValueError):
            reference_parts([0,16000],[{'sample_id':'a','reference_lexical':'你好','reference_alignment':[]}])

    def test_same_denominator_and_empty_reference_insertions(self):
        a=metric('二零一四年好','2014年好',True)
        b=metric('二零一四年好','2014年坏',True)
        self.assertEqual(a['cer']['reference_units'],b['cer']['reference_units'])
        self.assertEqual(a['cer']['errors'],0)
        self.assertEqual(b['cer']['errors'],1)
        self.assertEqual(metric('','你好',False)['cer']['errors'],2)


if __name__=='__main__':unittest.main()
