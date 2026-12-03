import unittest
from repetition_full import flagged,policy_texts,add_totals,empty_totals


class PolicyTests(unittest.TestCase):
    def test_flag_boundary_and_duration(self):
        self.assertFalse(flagged('嗯'*400,20))
        self.assertTrue(flagged('嗯'*401,20))
        self.assertFalse(flagged('嗯'*100,1))
        self.assertTrue(flagged('嗯'*101,1))

    def test_real_short_repetition_preserved(self):
        old='然后然后我们去下一个景点'
        self.assertEqual(policy_texts(old,'我们去下一个景点',20)['conditional'],old)

    def test_flagged_retry_never_selected_using_reference(self):
        old='嗯'*500;retry='嗯'*600
        self.assertEqual(policy_texts(old,retry,20),{'default':old,'conditional':retry,'all_1_1':retry})

    def test_micro_average_counts_include_empty_reference_insertions(self):
        totals=empty_totals()
        for errors,units in [(8,10),(7,0)]:
            scores={n:{m:{'errors':errors,'reference_units':units} for m in ['cer','wer']} for n in totals}
            add_totals(totals,scores)
        self.assertEqual(totals['conditional']['cer'],{'errors':15,'reference_units':10})


if __name__=='__main__':unittest.main()
