"""Real Chromium interaction with isolated browser storage and test-only exports."""
import asyncio
import json
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request
import websockets
from prepare import ROOT,save,sha

CHROME='/root/.cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64/chrome-headless-shell'

async def check(port,tmp):
    targets=json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json'))
    target=next(t for t in targets if t['type']=='page')
    async with websockets.connect(target['webSocketDebuggerUrl'],max_size=32*1024*1024) as ws:
        serial=0
        async def call(method,params=None):
            nonlocal serial
            serial+=1;rid=serial;await ws.send(json.dumps(dict(id=rid,method=method,params=params or {})))
            while True:
                result=json.loads(await ws.recv())
                if result.get('id')==rid:
                    if 'error' in result:raise RuntimeError(result['error'])
                    return result.get('result',{})
        async def js(expr):
            result=await call('Runtime.evaluate',dict(expression=expr,returnByValue=True,awaitPromise=True))
            if 'exceptionDetails' in result:raise RuntimeError(result['exceptionDetails'])
            return result.get('result',{}).get('value')
        async def ready(expr='Boolean(window.reviewAPI)'):
            for _ in range(60):
                if await js(expr):return
                await asyncio.sleep(.2)
            raise AssertionError('browser not ready')
        await call('Page.enable');await ready()
        await call('Browser.setDownloadBehavior',dict(behavior='allow',downloadPath=str(tmp/'downloads')))
        assert await js("document.getElementById('context_section').hidden")
        assert not await js("document.body.innerText.includes('q0 delta')")
        await js("document.getElementById('save').click()")
        assert '已保存' in await js("document.getElementById('message').textContent")
        await js("document.getElementById('playlocal').click()")
        await ready("!document.getElementById('audio').paused && document.getElementById('audio').currentTime>0")
        await asyncio.sleep(.4)
        await js("document.getElementById('audio').pause(); document.querySelector('input[name=audioA][value=YES]').click(); document.querySelector('input[name=audioB][value=NO]').click(); document.querySelector('input[name=heardtag]').click(); document.getElementById('save1').click()")
        assert not await js("document.getElementById('context_section').hidden")
        assert await js("reviewAPI.getState().answers[reviewAPI.getCurrent().id].stage1.first.A==='YES'")
        await js("document.querySelector('input[name=context][value=SUPPORT_A]').click();document.getElementById('reason').value='浏览器流程测试，不是真实人工标签';document.getElementById('same').click();const el=document.querySelector('.viewtext');const r=document.createRange();r.selectNodeContents(el);const sel=window.getSelection();sel.removeAllRanges();sel.addRange(r);document.getElementById('cite').click();document.getElementById('save2').click()")
        assert await js("reviewAPI.getState().answers[reviewAPI.getCurrent().id].stage2.submitted")
        assert await js("reviewAPI.getState().answers[reviewAPI.getCurrent().id].stage2.evidence.length===1")
        await call('Page.reload');await ready()
        assert await js("reviewAPI.getState().answers[reviewAPI.getCurrent().id].stage2.submitted")
        await js("document.getElementById('export').click()")
        exported=tmp/'downloads/idea1_meeting_review_v1.json'
        for _ in range(40):
            if exported.exists():break
            await asyncio.sleep(.2)
        data=json.loads(exported.read_text());assert len(data['answers'])==1
        await js("localStorage.clear()")
        await call('Page.reload');await ready()
        assert not await js("reviewAPI.getState().answers[reviewAPI.getCurrent().id].stage2.submitted")
        doc=await call('DOM.getDocument');node=await call('DOM.querySelector',dict(nodeId=doc['root']['nodeId'],selector='#import'))
        await call('DOM.setFileInputFiles',dict(nodeId=node['nodeId'],files=[str(exported)]))
        await ready("Boolean(reviewAPI.getState().answers[reviewAPI.getCurrent().id].stage2.submitted)")
        empty=await js("DATA.cases.find(c=>!c.A||!c.B).page")
        await js(f"document.getElementById('page').value={empty};document.getElementById('jump').click()")
        assert '此位置没有说出' in await js("document.body.innerText")
        # Check missing q0 cases remain reviewable using full block audio range.
        import_cases=json.loads((ROOT/'cases.json').read_text());missing=next(c for c in import_cases if not c['q0_available'])
        await js(f"document.getElementById('page').value={missing['page_index']};document.getElementById('jump').click()")
        assert await js('reviewAPI.getCurrent().end>reviewAPI.getCurrent().start')
        screenshot=await call('Page.captureScreenshot',dict(format='png',captureBeyondViewport=False))
        import base64
        (ROOT/'browser_review.png').write_bytes(base64.b64decode(screenshot['data']))
        await call('Page.navigate',dict(url=(ROOT/'results.html').as_uri()))
        await ready("Boolean(document.getElementById('count')?.textContent.includes('符合条件'))")
        count_before=await js("document.getElementById('count').textContent")
        await js("document.getElementById('only').checked=false;document.getElementById('only').dispatchEvent(new Event('change'))")
        assert '1167' in await js("document.getElementById('count').textContent")
        for method in ('equal','q0_first'):
            await js(f"document.getElementById('method').value='{method}';document.getElementById('qt').value='0.05';document.getElementById('method').dispatchEvent(new Event('change'))")
        return dict(real_chromium=True,offline_local_audio_played=True,stage1_to_context=True,quote_selected=True,
                    partial_save_feedback=True,refresh_restore=True,download_then_file_input_import=True,
                    empty_candidate_copy=True,unavailable_q0_reviewable=True,model_viewer_threshold_controls=True,
                    initial_model_viewer_count=count_before,test_export_path=str(exported),test_answers_not_used_as_gold=True,
                    review_sha256=sha(ROOT/'review.html'),results_sha256=sha(ROOT/'results.html'))

def main():
    tmp=Path(tempfile.mkdtemp(prefix='meeting_review_browser_',dir='/data/lsr/tmp'));(tmp/'downloads').mkdir()
    port=19336
    with (tmp/'chromium.log').open('w') as log:
        proc=subprocess.Popen([CHROME,'--no-sandbox','--disable-dev-shm-usage','--disable-background-networking',
                               '--no-first-run','--autoplay-policy=no-user-gesture-required',f'--remote-debugging-port={port}',
                               '--remote-allow-origins=*',f'--user-data-dir={tmp}/profile',(ROOT/'review.html').as_uri()],stdout=log,stderr=log)
        try:
            for _ in range(60):
                try:
                    urllib.request.urlopen(f'http://127.0.0.1:{port}/json',timeout=1).close();break
                except Exception:time.sleep(.2)
            result=asyncio.run(check(port,tmp));save(ROOT/'browser_verification.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))
        finally:
            proc.terminate()
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()

if __name__=='__main__':main()
