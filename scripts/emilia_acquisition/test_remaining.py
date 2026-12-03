import json
from pathlib import Path
import tempfile
import unittest

import process_remaining as runner


class RemainingTest(unittest.TestCase):
    def test_micro_counts_and_rejected_coverage(self):
        with tempfile.TemporaryDirectory(dir='/data/lsr/tmp') as tmp:
            out=Path(tmp)
            rows=[dict(dataset='emilia_b00004',recording_id=str(i)) for i in range(3)]
            completed=[]
            for i,n in enumerate([2,100]):
                path=out/str(i);path.mkdir();(path/'transcripts.jsonl').write_text(json.dumps({'id':i})+'\n')
                counts=dict(errors=1,reference_units=n,substitutions=1,deletions=0,insertions=0,rate=1/n)
                s=dict(recordings=1,groups={'emilia_b00004/zh/provided_segments/development':{'metrics':{'selected/normalized/cer':counts}}},
                    asr_alignment_status={'valid':1},reference_alignment_status={'valid':1},retry_count=0,still_flagged=0)
                completed.append((path,s,dict(hours=1)))
            checked={str(i):dict(status='passed' if i<2 else 'decode_error') for i in range(3)}
            result=runner.summarize_group(out,rows,checked,completed,'complete_with_decode_failures')
            self.assertEqual(result['pending_clips'],0)
            self.assertEqual(result['decode_rejected'],1)
            self.assertEqual(result['metrics']['selected/normalized/cer']['rate'],2/102)
            self.assertEqual(len((out/'transcripts.jsonl').read_text().splitlines()),2)
            with self.assertRaisesRegex(RuntimeError,'coverage'):
                runner.summarize_group(out,rows+[rows[0]],checked,completed,'complete')

    def test_group_scope_excludes_completed_baseline(self):
        rows=runner.group_rows('B00029')
        self.assertEqual(len(rows),340)
        self.assertTrue(all(r['dataset']=='emilia_b00029' and r['recording_id'].startswith('ZH_B00029_') for r in rows))
        self.assertEqual(len({r['recording_id'] for r in rows}),340)
        flattened=[r for batch in runner.common.batches(rows) for r in batch]
        self.assertEqual(flattened,rows)


if __name__=='__main__':unittest.main()
