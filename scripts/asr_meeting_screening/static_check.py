"""Offline HTML/data/JS checks. Does not launch a browser or test audio playback."""
import csv
from datetime import datetime, timezone
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
from prepare import ROOT, read, save, sha


class Scripts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.scripts = []
        self.current = None
        self.ids = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            self.ids.append(attrs['id'])
        if tag == 'script':
            self.current = dict(attrs=attrs, text='')

    def handle_data(self, data):
        if self.current is not None:
            self.current['text'] += data

    def handle_endtag(self, tag):
        if tag == 'script' and self.current is not None:
            self.scripts.append(self.current)
            self.current = None


def main():
    tmp = Path('/data/lsr/tmp/asr_meeting_static')
    tmp.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name in ('review', 'results'):
        parser = Scripts()
        parser.feed((ROOT / (name + '.html')).read_text())
        assert len(parser.ids) == len(set(parser.ids))
        for i, script in enumerate(parser.scripts):
            if script['attrs'].get('type') == 'application/json':
                data = json.loads(script['text'])
                if script['attrs'].get('id') == 'data':
                    cases = data['cases'] if name == 'review' else data
                    assert len(cases) == 1167 and len({r['id'] for r in cases}) == 1167
                    if name == 'review':
                        assert all('mapping' not in r and 'q0' not in r and 'text_meeting' not in r for r in cases)
                        assert all((ROOT / asset['path']).is_file() for asset in data['audio'])
                        assert data['dataset_id'] == sha(ROOT / 'cases.json')
                    else:
                        save(tmp / 'viewer_data.json', data)
            else:
                path = tmp / f'{name}_{i}.js'
                path.write_text(script['text'])
                subprocess.run(['node', '--check', str(path)], check=True)
        counts[name] = dict(unique_ids=len(parser.ids), cases=1167, syntax_checked=True)
    with (ROOT / 'grid_predictions.csv').open(encoding='utf-8-sig') as f:
        predictions = list(csv.DictReader(f))
    save(tmp / 'expected.json', predictions)
    script = r'''
const fs=require('fs'),vm=require('vm'),path=require('path');
const base=process.argv[2],source=fs.readFileSync(process.argv[3],'utf8');
const data=fs.readFileSync(path.join(base,'viewer_data.json'),'utf8');
const expected=JSON.parse(fs.readFileSync(path.join(base,'expected.json'),'utf8'));
const controls={data:{textContent:data},assets:{textContent:'[]'},tt:{value:'1'},qt:{value:'.03'},method:{value:'equal'}};
const prefix=source.slice(0,source.indexOf('function textElement'));
const sandbox={document:{getElementById:id=>controls[id]},expected};
vm.runInNewContext(prefix+`
const lookup=new Map(D.map(r=>[r.id,r]));
const labels={'疑似错误':'ERROR','预测正确':'CORRECT','空':'EMPTY','空（两路冲突）':'EMPTY','证据缺失/待处理':'NOT_EVALUATED'};
for(const p of expected){
 $('tt').value=p.text_threshold;$('qt').value=p.q0_threshold;$('method').value=p.method;
 const r=lookup.get(p.candidate_id),actual=predict(r),[td,qd]=directions(r);
 if(labels[actual]!==p.prediction||td!==p.text_direction||qd!==p.q0_direction)throw Error('Viewer/grid mismatch '+p.candidate_id);
}
`,sandbox,{timeout:30000});
console.log('Viewer predictions match',expected.length,'frozen grid rows. No browser launched.');
'''
    checker = tmp / 'viewer_logic_check.js'
    checker.write_text(script)
    subprocess.run(['node', str(checker), str(tmp), str(Path(__file__).with_name('results_app.js'))], check=True)
    save(ROOT / 'static_verification.json', dict(
        checked_at=datetime.now(timezone.utc).isoformat(), html=counts,
        viewer_predictions_match_grid=len(predictions),
        grid_sha256=sha(ROOT / 'grid_predictions.csv'),
        html_sha256={name:sha(ROOT / (name+'.html')) for name in counts},
        real_browser_test=False, audio_playback_tested=False,
        refresh_and_export_import_flow_tested=False,
        browser_status='PAUSED_BY_USER'))


if __name__ == '__main__':
    main()
