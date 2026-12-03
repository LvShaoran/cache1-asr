const prefix = 'asr_attribution_review_v1:';
const feedback = document.getElementById('feedback');
function saved(key) {
  try { return JSON.parse(localStorage.getItem(prefix + key) || 'null'); }
  catch (e) { feedback.textContent = '无法读取浏览器记录，请检查存储权限或备份。'; return null; }
}
function restore() {
  document.querySelectorAll('article[data-key]').forEach(card => {
    const item = saved(card.dataset.key);
    if (item) { card.querySelector('select').value = item.verdict; card.querySelector('textarea').value = item.notes; }
  });
}
document.querySelectorAll('article[data-key]').forEach(card => {
  const save = () => {
    const value = {key: card.dataset.key, sample_id: card.dataset.sample, case_id: card.dataset.case,
      verdict: card.querySelector('select').value, notes: card.querySelector('textarea').value,
      source: 'HUMAN_REVIEW_BROWSER', updated_at: new Date().toISOString()};
    try { localStorage.setItem(prefix + card.dataset.key, JSON.stringify(value)); feedback.textContent = '已保存到本浏览器。'; }
    catch (e) { feedback.textContent = '保存失败：请勿关闭页面，复制备注并检查浏览器存储。'; }
  };
  card.querySelector('select').addEventListener('change', save);
  card.querySelector('textarea').addEventListener('input', save);
});
restore();
document.getElementById('export').onclick = () => {
  try {
    const records = Object.keys(localStorage).filter(k => k.startsWith(prefix)).map(k => JSON.parse(localStorage.getItem(k)));
    const url = URL.createObjectURL(new Blob([JSON.stringify({version: 1, records}, null, 2)], {type:'application/json'}));
    const a = document.createElement('a'); a.href = url; a.download = 'asr_attribution_manual_review.json'; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (e) { feedback.textContent = '导出失败，请检查已有记录。'; }
};
document.getElementById('import').onchange = async event => {
  try {
    const data = JSON.parse(await event.target.files[0].text());
    const verdicts = ['', '同意自动判断', '不同意自动判断', '仍无法确定'];
    if (data.version !== 1 || !Array.isArray(data.records)) throw Error();
    data.records.forEach(r => {
      if (!r || typeof r.key !== 'string' || typeof r.case_id !== 'string' || typeof r.sample_id !== 'string' ||
          typeof r.notes !== 'string' || !verdicts.includes(r.verdict)) throw Error();
    });
    if (data.records.some(r => localStorage.getItem(prefix + r.key)) && !confirm('导入会覆盖同ID本地记录，是否继续？')) return;
    data.records.forEach(r => localStorage.setItem(prefix + r.key, JSON.stringify(r)));
    restore(); feedback.textContent = '已导入人工记录。';
  } catch (e) { feedback.textContent = '导入失败，文件格式或浏览器存储有误；部分写入可能已完成，请保留备份。'; }
};
