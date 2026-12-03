import unittest
from english_pause import metric,trigger,r


class EnglishPauseTests(unittest.TestCase):
    def test_english_words_and_normalization(self):
        v=metric('We have TWENTY dollars.','we have $20')
        self.assertEqual(v['wer']['errors'],0)
        self.assertEqual(metric('we go now','we now')['wer'],{'errors':1,'reference_units':3,'rate':1/3})

    def test_empty_reference_counts_insertions(self):
        v=metric('','hello there')
        self.assertEqual(v['wer'],{'errors':2,'reference_units':0,'rate':None})

    def test_shared_blocks_do_not_split_original(self):
        rows=[{'start_sample':2,'end_sample':8},{'start_sample':7,'end_sample':12}]
        self.assertEqual(r.common_blocks([0,5,10,15,20],rows),[(0,15),(15,20)])

    def test_retry_threshold_not_short_real_repetition(self):
        self.assertFalse(trigger('then then we go',10))
        self.assertFalse(trigger('a'*200,10));self.assertTrue(trigger('a'*201,10))


if __name__=='__main__':unittest.main()
