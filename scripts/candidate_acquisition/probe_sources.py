"""Read public source inventories only. No audio or credentials. Updated 2026-11-01."""
import concurrent.futures
import json
from pathlib import Path
import subprocess

OUT = Path('/data/lsr/tmp/candidate_acquisition')
SOURCES = {
    'aishell4': 'https://hf-mirror.com/api/datasets/AISHELL/AISHELL-4',
    'ramc': 'https://hf-mirror.com/api/datasets/EaseZh/magicdata_ramc',
    'mls': 'https://hf-mirror.com/api/datasets/facebook/multilingual_librispeech',
    'zeroth': 'https://hf-mirror.com/api/datasets/Bingsu/zeroth-korean',
    'summ_re': 'https://hf-mirror.com/api/datasets/linagora/SUMM-RE',
    'icsi_index': 'https://groups.inf.ed.ac.uk/ami/ICSIsignals/NXT/',
    'ami_index': 'https://groups.inf.ed.ac.uk/ami/AMIsignals/',
}

def fetch(item):
    name, url = item
    dest = OUT / (name + '.source')
    p = subprocess.run(['/usr/bin/curl', '-fLsS', '--connect-timeout', '15', '--max-time', '45', url, '-o', str(dest)], capture_output=True)
    result = {'name': name, 'returncode': p.returncode}
    if p.returncode == 0:
        result['bytes'] = dest.stat().st_size
        if '/api/' in url:
            data = json.loads(dest.read_text())
            result.update(revision=data.get('sha'), gated=data.get('gated'), files=len(data.get('siblings', [])))
    return result

if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(fetch, SOURCES.items()):
            print(json.dumps(result), flush=True)
