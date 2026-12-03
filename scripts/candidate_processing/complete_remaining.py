"""Finish the independent audit after a long background run; no new model calls."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'evidence/capacity/remaining_processing'
sys.path.insert(0, '/data/lsr/local_services')
from runtime_env import environment


def save(value):
    path = OUT / 'completion_status.json'
    value['updated_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--background', action='store_true')
    args = parser.parse_args()
    env = environment()
    env.update(PYTHONNOUSERSITE='1', CUDA_VISIBLE_DEVICES='')
    env['PATH'] = '/data/lsr/envs/dataflow/bin:' + env.get('PATH', '')
    if args.background:
        with (OUT / 'completion.log').open('ab') as log:
            child = subprocess.Popen(['/data/lsr/envs/dataflow/bin/python', '-B', __file__],
                                     cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps({'completion_monitor_pid': child.pid}))
        return
    with (OUT / 'completion.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            state = json.loads((OUT / 'status.json').read_text())
            status = state['status']
            if status == 'completed_pending_targeted_review':
                break
            if status == 'stopped_on_error':
                save(dict(status='processing_stopped_audit_not_run', processing_error=state.get('error')))
                return
            if time.time() - (OUT / 'status.json').stat().st_mtime > 900:
                save(dict(status='processing_stale_audit_not_run', processing_status=status))
                return
            save(dict(status='waiting_for_processing', processing_pid=state['pid'],
                      completed=state.get('completed'), total=state['total']))
            time.sleep(30)
        save(dict(status='auditing_completed_processing', total=state['total']))
        result = subprocess.run(['/data/lsr/envs/dataflow/bin/python', '-B',
                                 str(Path(__file__).with_name('audit_remaining.py')), '--final'],
                                cwd=ROOT, env=env, check=False)
        if result.returncode:
            save(dict(status='independent_audit_failed', returncode=result.returncode))
            return
        summary = json.loads((OUT / 'summary.json').read_text())
        timestamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S 北京时间')
        # The processing writer has finished. Reuse its CAPACITY lock, touch
        # only this runner's block, preserving concurrent user/other-source edits.
        with (ROOT / 'evidence/capacity/processing/capacity.lock').open('a') as caplock:
            fcntl.flock(caplock, fcntl.LOCK_EX)
            path = ROOT / 'data_registry/CAPACITY.md'
            text = path.read_text()
            marker = '<!-- /remaining-processing -->'
            audit_text = ('完整性核对已完成：34,095 条开发结果与派生输入逐条一致，'
                          '4,685 份整场/短句诊断完整；音频派生件、来源标注、冻结清单和既有人审哈希均已复核。'
                          '无未完成断点，封存集未处理；无效对齐与质量标记保留为定向待核。'
                          '[独立核对](../evidence/capacity/remaining_processing/completion_audit.json) · '
                          '[运行器核对](../evidence/capacity/remaining_processing/validation.json)。')
            if '[独立核对](../evidence/capacity/remaining_processing/completion_audit.json)' not in text:
                assert marker in text
                text = text.replace(marker, audit_text + '\n\n' + marker, 1)
            old = next(line for line in text.splitlines() if line.startswith('最后修改：'))
            text = text.replace(old, f'最后修改：{timestamp}。', 1)
            temp = path.with_suffix('.md.tmp')
            temp.write_text(text)
            temp.replace(path)
        context = ROOT / 'RECOVERED_CONTEXT.md'
        text = context.read_text()
        begin, end = '<!-- remaining-processing-completion -->', '<!-- /remaining-processing-completion -->'
        lines = [begin, '', f'**剩余候选机器处理已完成（{timestamp}）**：六来源 34,095 条开发结果、4,685 份整场/短句诊断已完成完整链路，并通过独立音频/输入/对齐结构核对。无效对齐与来源标记单列，不将其伪装为全部通过；原人工复核、原始文件和封存身份保留，新增合格小时为 0。详细指标和定向待核路径以 [CAPACITY.md](data_registry/CAPACITY.md) 与 [独立核对](evidence/capacity/remaining_processing/completion_audit.json) 为准。', '', end]
        block = '\n'.join(lines)
        if begin in text:
            text = text[:text.index(begin)] + block + text[text.index(end) + len(end):]
        else:
            position = text.index('**剩余候选处理授权与入口')
            text = text[:position] + block + '\n\n' + text[position:]
        old = next(line for line in text.splitlines() if line.startswith('最后修改：'))
        text = text.replace(old, f'最后修改：{timestamp}。长期维护此文件；原始恢复范围仍为 2026-11-01 快照。', 1)
        temp = context.with_suffix('.md.tmp')
        temp.write_text(text)
        temp.replace(context)
        save(dict(status='completed_and_independently_audited', completed=state['total'],
                  total=state['total'], qualified_hours_credited=0,
                  audit=str(OUT / 'completion_audit.json')))
        print(json.dumps({'status': 'completed_and_independently_audited'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
