import copy
import unittest
from production_lane_recovery import endpoint_hash, manifest_lane, select_job, transient_failure


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.lanes = [dict(asr_url=f'http://127.0.0.1:{b+2}/v1/audio/transcriptions',
                           aligner_url=f'http://127.0.0.1:{b+10}/v1/align',
                           sed_url=f'http://127.0.0.1:{b+15}/v1/audio/events') for b in [9200,9900]]
        self.manifest = dict(config={s:dict(endpoint_sha256=endpoint_hash(self.lanes[1][k]))
                             for s,k in [('asr','asr_url'),('retry','asr_url'),('aligner','aligner_url'),('sed','sed_url')]})

    def test_resumed_job_must_return_to_original_full_lane(self):
        self.assertEqual(manifest_lane(self.manifest,self.lanes),1)
        self.assertIsNone(select_job([4],0,{4:1},{},0))
        self.assertEqual(select_job([4],1,{4:1},{},0),4)

    def test_different_sed_or_duplicate_lanes_refuse_cache_reuse(self):
        altered=copy.deepcopy(self.manifest)
        altered['config']['sed']['endpoint_sha256']=endpoint_hash(self.lanes[0]['sed_url'])
        with self.assertRaises(ValueError):manifest_lane(altered,self.lanes)
        with self.assertRaises(ValueError):manifest_lane(self.manifest,self.lanes+[self.lanes[1]])

    def test_pinned_work_precedes_new_work_and_backoff_preserves_other_work(self):
        self.assertEqual(select_job([0,1,2],1,{2:1},{},10),2)
        self.assertEqual(select_job([0,1,2],1,{2:1},{2:20},10),0)
        self.assertEqual(select_job([2],1,{2:1},{2:20},20),2)

    def test_only_current_transport_failure_is_retryable(self):
        error='RuntimeError: SED service connection error or timeout'
        self.assertTrue(transient_failure('Traceback\n'+error+'\n'))
        self.assertFalse(transient_failure(error+'\nValueError: Frozen run differs'))
        self.assertFalse(transient_failure('RuntimeError: SED service failed (HTTP 401)'))
        self.assertFalse(transient_failure('AssertionError: checksum mismatch'))


if __name__=='__main__':unittest.main()
