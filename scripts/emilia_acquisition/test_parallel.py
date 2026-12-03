import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import process_parallel as runner


class SchedulerTest(unittest.TestCase):
    def test_distinct_longest_first_and_sticky_endpoints(self):
        plan={'groups':{name:{'seconds':seconds} for name,seconds in [('a',10),('b',60),('c',40),('d',80)]}}
        assignments={'a':0};active={'a':{'lane':0}};done=set()
        for lane,expected in [(1,'d'),(2,'b'),(3,'c')]:
            group=runner.next_group(plan,assignments,done,active,lane)
            self.assertEqual(group,expected)
            assignments[group]=lane;active[group]={'lane':lane}
        self.assertIsNone(runner.next_group(plan,assignments,done,active,0))
        active.pop('b')
        self.assertIsNone(runner.next_group(plan,assignments,done,active,1))
        self.assertEqual(runner.next_group(plan,assignments,done,active,2),'b')

    def test_pid_identity_rejects_reuse(self):
        identity=runner.identity(os.getpid())
        self.assertTrue(runner.alive(identity))
        self.assertFalse(runner.alive(dict(identity,start_ticks='wrong')))

    def test_inherited_lock_prevents_duplicate_scheduler(self):
        with tempfile.TemporaryDirectory(dir='/data/lsr/tmp') as tmp:
            path=Path(tmp)/'lock'
            with path.open('a+') as parent:
                fcntl.flock(parent,fcntl.LOCK_EX|fcntl.LOCK_NB)
                code='import fcntl,sys; f=open(sys.argv[1],"a+");\ntry: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)\nexcept BlockingIOError: sys.exit(0)\nsys.exit(1)'
                p=subprocess.run([sys.executable,'-B','-c',code,str(path)],pass_fds=(parent.fileno(),))
                self.assertEqual(p.returncode,0)

    def test_done_marker_checks_artifacts(self):
        with tempfile.TemporaryDirectory(dir='/data/lsr/tmp') as tmp:
            root=Path(tmp);directory=root/'groups/a';directory.mkdir(parents=True)
            runner.save(root/'plan.json',dict(groups={'a':{'clips':1}}))
            runner.save(directory/'summary.json',dict(status='complete',pending_clips=0,processed_clips=1,decode_rejected=0))
            runner.save(directory/'plan.json',dict(test=1))
            (directory/'transcripts.jsonl').write_text('{}\n')
            with patch.object(runner,'OUT',root):
                runner.finish('a');self.assertTrue(runner.validate_done('a'))
                (directory/'transcripts.jsonl').write_text('changed')
                with self.assertRaisesRegex(RuntimeError,'hash differs'):runner.validate_done('a')


if __name__=='__main__':unittest.main()
