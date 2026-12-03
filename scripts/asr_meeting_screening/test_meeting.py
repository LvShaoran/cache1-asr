import unittest
from prepare import find_segment,norm_map,raw_range,make_views
from evaluate_review import metrics,support

class MeetingTests(unittest.TestCase):
    def test_offsets_survive_punctuation(self):
        text='甲，乙 丙。';n,p=norm_map(text)
        self.assertEqual(n,'甲乙丙')
        self.assertEqual(text[slice(*raw_range(text,p,1,3))],'乙 丙')
        self.assertEqual(raw_range(text,p,1,1),[2,2])
    def test_cross_segment_and_empty_boundary_are_not_fabricated(self):
        parts=[dict(lo=0,hi=3,key='a'),dict(lo=3,hi=5,key='b')]
        self.assertEqual(find_segment(parts,2,4),[])
        self.assertEqual(find_segment(parts,3,3),[])
        self.assertEqual(find_segment(parts,0,0),[parts[0]])
        self.assertEqual(find_segment(parts,4,4),[parts[1]])
    def case(self):
        return dict(mapping={'A':'hypothesis','B':'reference'},reference='莉',hypothesis='丽',
                    reference_full='联系张莉',hypothesis_full='联系张丽',reference_range=[3,4],hypothesis_range=[3,4],
                    speakers=['speaker1'],block_start=10,block_end=12,recording_id='r',source_record_path='p',block_id='b')
    def timeline(self):
        return [dict(kind='reference_turn',text='茉莉的莉',id='prior',start_sec=1,end_sec=3,speaker=['speaker1']),
                dict(kind='reference_turn',text='联系张莉',id='target',start_sec=10,end_sec=12,speaker=['speaker1']),
                dict(kind='reference_turn',text='稍后联系',id='future',start_sec=13,end_sec=14,speaker=['speaker2'])]
    def test_single_control_does_not_see_extra_context(self):
        p,_=make_views(self.case(),self.timeline(),0)
        self.assertEqual(len(p['context_views']),2)
        self.assertEqual(p['candidates'],{'A':'丽','B':'莉'})
    def test_context_is_complete_and_provenance_retained(self):
        p,a=make_views(self.case(),self.timeline(),8)
        extras=p['context_views'][2:]
        self.assertEqual([v['text'] for v in extras],['茉莉的莉','稍后联系'])
        self.assertEqual(a['context_2']['start_sec'],13)
        self.assertEqual(a['context_2']['asr_visibility'],'UNKNOWN')
        self.assertTrue(all(v['asr_visible'] is None for v in extras))
    def test_budget_drops_whole_unit_without_truncating(self):
        p,_=make_views(self.case(),self.timeline(),8,3)
        self.assertEqual(len(p['context_views']),2)
    def test_human_mapping_and_unknown(self):
        c={'mapping':{'A':'hypothesis','B':'reference'}}
        self.assertEqual(support(c,{'A':'NO','B':'YES'}),'ERROR')
        self.assertEqual(support(c,{'A':'YES','B':'YES'}),'CORRECT')
        self.assertEqual(support(c,{'A':'NO','B':'UNCERTAIN'}),'UNKNOWN')
    def test_partial_review_empty_and_missing_are_not_correct_gold(self):
        preds=[dict(candidate_id=str(i),page_index=i,prediction=p) for i,p in enumerate(['ERROR','EMPTY','NOT_EVALUATED','ERROR','CORRECT','ERROR'])]
        gold={str(i):dict(integrated=g,seen_model=False) for i,g in enumerate(['ERROR','ERROR','ERROR','CORRECT','CORRECT'])}
        m=metrics(preds,gold,'integrated')
        self.assertEqual([m[k] for k in ('TP','FP','FN','TN')],[1,1,2,1])
        self.assertEqual(m['reviewed'],5)
        self.assertEqual(m['fn_by_output'],{'FN_EMPTY':1,'FN_NOT_EVALUATED':1})
    def test_seen_model_sensitivity(self):
        preds=[dict(candidate_id='x',page_index=1,prediction='ERROR')]
        gold={'x':dict(integrated='CORRECT',seen_model=True)}
        self.assertEqual(metrics(preds,gold,'integrated')['FP'],1)
        self.assertEqual(metrics(preds,gold,'integrated',True)['unknown_alarms'],1)

if __name__=='__main__':unittest.main()
