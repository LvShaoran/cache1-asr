"""Verify the unattended transitions without waiting or calling real services."""
import fcntl
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import kespeech_auto_intake as intake
import watch_kespeech_upload as watcher


class WatcherTest(unittest.TestCase):
    def test_handoff_waits_for_worker_lock_then_acquires(self):
        with tempfile.TemporaryDirectory(dir='/data/lsr/tmp', prefix='kespeech-handoff-test-') as tmp:
            root = Path(tmp)
            intake.save(root/'active_step.json', dict(step='extract', pid=123))
            intake.save(root/'extraction_progress.json', dict(files=42))
            with (root/'run.lock').open('a') as worker, (root/'run.lock').open('a') as controller:
                fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    watcher.acquire_lock(controller)
                def release(seconds):
                    self.assertEqual(seconds, 10)
                    fcntl.flock(worker, fcntl.LOCK_UN)
                with patch.object(watcher, 'OUT', root), \
                     patch.object(watcher, 'state') as state, \
                     patch.object(watcher.time, 'sleep', side_effect=release):
                    watcher.acquire_lock(controller, wait_for_worker=True)
                self.assertEqual(state.call_args.args, ('extract',))
                self.assertEqual(state.call_args.kwargs['detail'], dict(files=42))
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_upload_then_extraction_then_meeting_wait_then_pipeline(self):
        with tempfile.TemporaryDirectory(dir='/data/lsr/tmp', prefix='kespeech-watch-test-') as tmp:
            root = Path(tmp)
            data, out, base = root/'data', root/'out', root/'base'
            data.mkdir()
            out.mkdir()
            meeting = base/'zh_meeting_processing/status.json'
            intake.save(meeting, dict(stage='processing', completed_jobs=224, total_jobs=488))
            expected = {'KeSpeech.tar.gz.aa': 3}
            epoch = [0]
            steps = []
            stages = []
            actual_state = watcher.state
            def state(stage, **kw):
                stages.append(stage)
                return actual_state(stage, **kw)
            def sleep(seconds):
                self.assertEqual(seconds, 1800)
                epoch[0] += seconds
                if epoch[0] == 1800:
                    (data/'KeSpeech.tar.gz.aa').write_bytes(b'abc')
                if epoch[0] == 5400:
                    intake.save(meeting, dict(stage='complete', completed_jobs=488, total_jobs=488))
                if epoch[0] > 5400:
                    self.fail('Watcher did not proceed automatically')
            def step(name, env, fd):
                steps.append(name)
                if name == 'extract':
                    intake.save(out/'extraction_receipt.json', dict(volumes=intake.snapshot(data, expected)))
                elif name == 'prepare':
                    intake.save(out/'selection.json', dict(hours=50))
                elif name == 'pipeline':
                    intake.save(base/'kespeech_processing/status.json',
                                dict(stage='complete', completed_records=100, completed_input_hours=50, failed=[]))
            with patch.object(intake, 'DATA', data), patch.object(intake, 'BASE', base), \
                 patch.object(watcher, 'OUT', out), patch.object(intake, 'space'), \
                 patch.object(intake, 'expected_volumes', return_value=expected), \
                 patch.object(watcher, 'state', side_effect=state), \
                 patch.object(watcher, 'run_step', side_effect=step), \
                 patch.object(watcher.time, 'time', side_effect=lambda: epoch[0]), \
                 patch.object(watcher.time, 'sleep', side_effect=sleep):
                watcher.loop({}, 0)
            self.assertEqual(steps, ['extract', 'prepare', 'pipeline'])
            self.assertEqual(stages, ['waiting_upload', 'waiting_upload_stable', 'waiting_meeting_pipeline', 'complete'])
            self.assertEqual(json.loads((out/'status.json').read_text())['completed_hours'], 50)


if __name__ == '__main__':
    unittest.main()
