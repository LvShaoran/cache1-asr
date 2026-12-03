import unittest
from evaluate_blind import validate_labels, evaluate


class BlindEvaluationTests(unittest.TestCase):
    def fixture(self):
        case=dict(candidate_id='x',cohort='VALIDATION_PENDING_BLIND_GOLD',
                  reference='张莉来了，茉莉的莉',hypothesis='张力来了，茉莉的莉',
                  span=dict(reference_char_range=[1,2],hypothesis_char_range=[1,2]))
        row=dict(status='confirmed',heard=True,audibility='CLEAR',heard_text='zhang li',
                 audio_A='YES',audio_B='YES',context_A='YES',context_B='NO',final_A='YES',final_B='NO',
                 asr_visible='YES',second_review='NO',quote='茉莉的莉',evidence_source='A',reason='同一人明确解释字形')
        data=dict(schema_version='step-one-blind-v1',dataset_id='test',annotator='test reviewer',annotations={'x':row})
        private=dict(dataset_id='test',mapping={'x':{'A':'reference','B':'hypothesis'}})
        return case,row,data,private

    def test_context_requires_visible_locatable_cue(self):
        case,row,data,private=self.fixture()
        self.assertEqual(validate_labels(data,[case],private)['x']['status'],'ERROR')
        row['asr_visible']='UNCERTAIN'
        self.assertEqual(validate_labels(data,[case],private)['x']['status'],'UNCERTAIN')
        row['asr_visible']='YES';row['quote']='张莉'
        with self.assertRaises(ValueError):validate_labels(data,[case],private)

    def test_pending_second_review_and_conflict_are_not_gold_error(self):
        case,row,data,private=self.fixture();row['audio_B']='NO';row['quote']=''
        self.assertEqual(validate_labels(data,[case],private)['x']['status'],'ERROR')
        row['second_review']='YES'
        self.assertEqual(validate_labels(data,[case],private)['x']['status'],'UNCERTAIN')
        row['second_review']='NO';row['final_B']='YES'
        self.assertEqual(validate_labels(data,[case],private)['x']['status'],'UNCERTAIN')

    def test_drafts_and_missing_do_not_become_negative_gold(self):
        case,row,data,private=self.fixture();row.clear();row['status']='draft'
        self.assertEqual(validate_labels(data,[case],private),{})

    def test_posthoc_cue_does_not_penalize_audio_compatible_asr(self):
        case,row,data,private=self.fixture()
        row['asr_visible']='NO';row['final_B']='YES'
        result=validate_labels(data,[case],private)['x']
        self.assertEqual(result['status'],'NOT_ERROR')
        self.assertEqual(result['reason'],'POSTHOC_CUE_NOT_AVAILABLE_TO_ASR')

    def test_precision_denominators_and_uncertain_are_explicit(self):
        rows=[]
        for i in range(4):
            decision=dict(decision='ASR_AUDIO_ERROR' if i<3 else 'UNRESOLVED',
                          count_as_asr_content_error=True if i<3 else None,review_priority='NORMAL')
            rows.append(dict(candidate_id=str(i),cohort='VALIDATION_PENDING_BLIND_GOLD',
                             decision_baseline=decision,decision_with_q0=decision))
        gold={str(i):dict(status=status,reason='fixture') for i,status in enumerate(['ERROR','NOT_ERROR','UNCERTAIN','ERROR'])}
        r=evaluate(rows,gold)['rules']['decision_with_q0']
        self.assertEqual(r['screened_uncertain'],1);self.assertEqual(r['screened_explicitly_denied'],1)
        self.assertEqual(r['precision_on_resolved'],.5);self.assertEqual(r['precision_lower_bound'],1/3)
        self.assertEqual(r['recall'],.5);self.assertEqual(r['unresolved_rate'],.25)
        pending=evaluate(rows,{})['rules']['decision_with_q0']
        self.assertIsNone(pending['precision_on_resolved']);self.assertIsNone(pending['recall'])


if __name__=='__main__':unittest.main()
