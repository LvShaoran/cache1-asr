import unittest
from pause_segmentation import pause_candidates,select_cuts,comparison_blocks,r


class PauseTests(unittest.TestCase):
    def test_energy_rejects_vad_gap_with_loud_sound(self):
        wave=r.np.ones(4*16000,dtype='float32')
        vad=[[0,1.5],[2.5,4]]
        self.assertFalse(pause_candidates(wave,vad)[0]['reliable'])
        wave[int(1.5*16000):int(2.5*16000)]=.01
        self.assertTrue(pause_candidates(wave,vad)[0]['reliable'])

    def test_latest_target_pause_preserves_context(self):
        wave=r.np.ones(40*16000,dtype='float32')
        options=[dict(sample=t*16000,gap_seconds=.5,reliable=True) for t in [6,16,23]]
        cuts,_=select_cuts(wave,options)
        self.assertEqual(cuts,[0,23*16000,40*16000])

    def test_long_pause_ends_shorter_turn(self):
        wave=r.np.ones(20*16000,dtype='float32')
        cuts,_=select_cuts(wave,[dict(sample=8*16000,gap_seconds=2,reliable=True)])
        self.assertEqual(cuts,[0,8*16000,20*16000])

    def test_no_pause_still_covers_every_sample_once(self):
        wave=r.np.zeros(62*16000,dtype='float32');cuts,why=select_cuts(wave,[])
        self.assertEqual(sum(b-a for a,b in zip(cuts,cuts[1:])),len(wave))
        self.assertTrue(all(0<b-a<=25*16000 for a,b in zip(cuts,cuts[1:])))
        self.assertIn('length_limit_low_energy_possible_word_cut',why[cuts[1]])

    def test_common_blocks_protect_both_old_schemes(self):
        old=[dict(start_sample=1,end_sample=5)]
        legacy=[dict(start_sample=4,end_sample=8)]
        self.assertEqual(comparison_blocks([0,3,6,9,12],old,legacy),[(0,9),(9,12)])


if __name__=='__main__':unittest.main()
