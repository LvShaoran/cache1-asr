(function () {
  'use strict';
  const C = window.AnnotationCore;
  const $ = id => document.getElementById(id);
  const data = JSON.parse($('dataset').textContent);
  const key = 'idea1-audio-annotations-v1:' + data.dataset_id;
  const cases = data.cases;
  let state = C.fresh(data), dirty = false, audioId = null;
  let knownStored = null, storageBlocked = false;
  function notify(message, error = false) {
    $('notice').textContent = message;
    $('notice').classList.toggle('error', error);
    $('notice').hidden = false;
  }
  function hasAnswers(s) { return Object.keys(s.annotations).length > 0; }
  try {
    const embedded = JSON.parse($('saved-state').textContent);
    if (embedded) state = C.validate(embedded, data);
    try {
      knownStored = localStorage.getItem(key);
      if (knownStored) {
        const local = C.validate(JSON.parse(knownStored), data);
        if (!hasAnswers(state) || (Date.parse(local.updated_at || '') || 0) > (Date.parse(state.updated_at || '') || 0)) {
          if (!hasAnswers(state) || window.confirm('本机有比此 HTML 更新的草稿。确定：恢复本机草稿；取消：使用 HTML 中保存的版本。')) {
            state = local;
            notify('已恢复浏览器中的标注草稿。请记得下载 JSON，保存到文件。');
          }
        } else if (hasAnswers(state)) notify('已恢复此 HTML 中保存的标注进度。');
      } else if (hasAnswers(state)) notify('已恢复此 HTML 中保存的标注进度。');
    } catch (e) {
      notify('浏览器草稿不可用；仍可标注并下载 JSON 或完整 HTML。' + e.message, true);
      storageBlocked = true;
    }
  } catch (e) {
    // A damaged embedded snapshot must not quietly start a new annotation session.
    notify('此 HTML 内的标注快照无效：' + e.message + ' 请使用原始页面导入已保存的 JSON。', true);
    document.querySelector('main').hidden = true;
    for (const id of ['exportJson', 'exportHtml', 'importJson']) $(id).disabled = true;
    return;
  }
  let index = Math.max(0, cases.findIndex(c => c.candidate_id === state.last_candidate_id));
  function current() { return cases[index]; }
  function annotation(c = current()) { return state.annotations[c.candidate_id] || C.blank(); }
  function persist() {
    state.last_candidate_id = current().candidate_id;
    try {
      if (storageBlocked) throw new Error('浏览器自动暂存不可用');
      const disk = localStorage.getItem(key);
      if (disk !== knownStored) {
        storageBlocked = true;
        notify('另一个页面已更新本机草稿。为避免覆盖，当前页停止自动暂存；请先保存当前 JSON，再选择要继续的版本。', true);
        throw new Error('发现另一页的草稿');
      }
      const serialized = JSON.stringify(state);
      localStorage.setItem(key, serialized);
      knownStored = serialized;
      $('storageStatus').textContent = '已暂存到本机浏览器';
    } catch (e) {
      $('storageStatus').textContent = '请下载文件保存：' + e.message;
    }
  }
  function displaySupport(a, c) {
    const s = a.audio_support;
    if (!s) return '等待两侧判断';
    if (s === 'BOTH_COMPATIBLE') return 'A、B 都符合';
    if (s === 'NEITHER_COMPATIBLE') return 'A、B 都不符合';
    if (s === 'UNCERTAIN') return '听音后仍无法确定';
    const supported = s === 'REFERENCE_ONLY' ? 'reference' : 'hypothesis';
    return '仅候选 ' + (c.a_side === supported ? 'A' : 'B') + ' 符合';
  }
  function visible(c, i) {
    const a = annotation(c), filter = $('filter').value;
    if (filter === 'pending' && a.status === 'confirmed') return false;
    if (filter === 'confirmed' && a.status !== 'confirmed') return false;
    if (filter === 'uncertain' && a.audio_support !== 'UNCERTAIN') return false;
    if (filter === 'supplement' && a.status !== 'needs_supplement') return false;
    if (filter === 'second_review' && !['YES', 'UNCERTAIN'].includes(a.second_review_required)) return false;
    const q = $('search').value.trim().toLowerCase();
    return !q || String(i + 1) === q || [c.candidate_id, c.reference, c.hypothesis].some(t => t.toLowerCase().includes(q));
  }
  function progress() {
    const confirmed = cases.filter(c => annotation(c).status === 'confirmed').length;
    const drafts = Object.values(state.annotations).filter(a => a.status === 'draft').length;
    const supplements = Object.values(state.annotations).filter(a => a.status === 'needs_supplement').length;
    $('counts').textContent = `已确认 ${confirmed} / ${cases.length} · 草稿 ${drafts} · 旧版待补充 ${supplements}`;
    $('progress').max = cases.length; $('progress').value = confirmed;
    $('list').replaceChildren();
    cases.forEach((c, i) => {
      if (!visible(c, i)) return;
      const b = document.createElement('button');
      b.textContent = i + 1;
      b.classList.toggle('active', i === index);
      if (state.annotations[c.candidate_id]) b.classList.add(annotation(c).status);
      b.title = `${i + 1} · ${annotation(c).status === 'confirmed' ? '已确认' : '未确认'}`;
      b.setAttribute('aria-label', '打开第 ' + (i + 1) + ' 条');
      b.addEventListener('click', () => go(i));
      $('list').append(b);
    });
    $('listEmpty').hidden = $('list').children.length !== 0;
    $('recordStatus').textContent = annotation().status === 'confirmed' ? '已确认' :
      (annotation().status === 'needs_supplement' ? '原判断已保留，请补充新增字段' : (state.annotations[current().candidate_id] ? '草稿，待确认' : '未标注'));
  }
  function renderDecision() {
    const a = annotation();
    $('decision').textContent = displaySupport(a, current());
  }
  function edit() {
    const c = current(), a = C.blank();
    for (const letter of ['A', 'B']) {
      const side = C.sideFor(c.a_side, letter);
      const selected = document.querySelector('input[name="choice' + letter + '"]:checked');
      a[side + '_supported'] = selected ? selected.value : null;
    }
    a.audio_support = C.derive(a.reference_supported, a.hypothesis_supported);
    a.audibility = $('audibility').value || null;
    a.tags = Array.from($('tags').querySelectorAll('input:checked')).map(x => x.value);
    a.notes = $('notes').value;
    for (const k of Object.keys(C.detailChoices)) a[k] = $(k).value || null;
    for (const k of C.detailText) a[k] = $(k).value;
    a.reviewed_audio = $('reviewed').checked;
    a.updated_at = new Date().toISOString();
    state.annotations[c.candidate_id] = a;
    state.updated_at = a.updated_at;
    dirty = true;
    persist(); renderDecision(); progress();
  }
  function sentence(node, text, range) {
    // Python ranges use Unicode code points, not JavaScript UTF-16 offsets.
    const chars = Array.from(text), [start, end] = range;
    const mark = document.createElement('mark');
    mark.textContent = chars.slice(start, end).join('') || '∅ 此处无文字';
    if (start === end) mark.className = 'empty';
    node.replaceChildren(document.createTextNode(chars.slice(0, start).join('')), mark,
      document.createTextNode(chars.slice(end).join('')));
  }
  function render() {
    const c = current(), a = annotation();
    $('position').textContent = `第 ${index + 1} / ${cases.length} 条`;
    $('candidateId').textContent = c.candidate_id;
    $('duration').textContent = c.duration_sec.toFixed(2) + ' 秒 · 完整原音频';
    if (audioId !== c.candidate_id) {
      $('audio').pause(); $('audio').src = c.audio_data; $('audio').load();
      $('audio').playbackRate = Number($('speed').value); audioId = c.candidate_id;
    }
    $('multiDifference').hidden = c.number_of_differences_in_recording <= 1;
    $('multiDifference').textContent = `这段录音共有 ${c.number_of_differences_in_recording} 处文字差异。本条只评价黄色高亮处，其他差异留作背景。`;
    for (const letter of ['A', 'B']) {
      const side = C.sideFor(c.a_side, letter);
      $('label' + letter).textContent = '候选 ' + letter;
      sentence($('text' + letter), c[side], c.span[side + '_char_range']);
      $('options' + letter).replaceChildren();
      for (const [value, label] of [['YES', '是，音频支持'], ['NO', '否，音频不支持'], ['UNCERTAIN', '无法确定']]) {
        const line = document.createElement('label'), radio = document.createElement('input');
        line.className = 'option'; radio.type = 'radio'; radio.name = 'choice' + letter; radio.value = value;
        radio.checked = a[side + '_supported'] === value;
        radio.addEventListener('change', edit);
        line.append(radio, document.createTextNode(label)); $('options' + letter).append(line);
      }
    }
    $('audibility').value = a.audibility || '';
    $('notes').value = a.notes; $('reviewed').checked = a.reviewed_audio;
    for (const k of Object.keys(C.detailChoices)) $(k).value = a[k] || '';
    for (const k of C.detailText) $(k).value = a[k];
    for (const box of $('tags').querySelectorAll('input')) box.checked = a.tags.includes(box.value);
    $('annotator').value = state.annotator;
    $('previous').disabled = index === 0; $('next').disabled = index === cases.length - 1;
    renderDecision(); progress();
  }
  function go(i) {
    if (i < 0 || i >= cases.length) return;
    index = i; persist(); render();
  }
  function confirm() {
    const a = annotation();
    if (!C.ready(a)) {
      notify('请完成 A、B 两侧判断、可辨认程度、口音/上下文/实体身份/人名同音判断、置信程度、第二人复核需求，并勾选已听音。无法判断的项目可以选“无法确定”。', true);
      return;
    }
    a.status = 'confirmed'; a.updated_at = new Date().toISOString();
    state.annotations[current().candidate_id] = a; state.updated_at = a.updated_at; dirty = true;
    persist();
    const next = cases.map((c, i) => i).slice(index + 1).concat(cases.map((c, i) => i).slice(0, index))
      .find(i => annotation(cases[i]).status !== 'confirmed');
    if (next === undefined) { render(); notify('全部样本已确认。请点击“保存标注 JSON”下载完整结果。'); }
    else { notify(`第 ${index + 1} 条已确认，已切换到下一条未确认样本。`); go(next); }
  }
  function download(blob, name) {
    const url = URL.createObjectURL(blob), a = document.createElement('a');
    a.href = url; a.download = name; document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    dirty = false;
    notify('已请求浏览器下载：' + name + '。请确认文件已出现在下载目录；原始 CSV 和服务器文件不会被改写。');
  }
  function stamp() { return new Date().toISOString().replace(/[:.]/g, '-'); }
  $('exportJson').addEventListener('click', () => {
    try {
      const copy = C.validate(state, data);
      copy.exported_at = new Date().toISOString(); copy.source_sha256 = data.source_sha256;
      copy.cases = cases.map(({ audio_data, ...rest }) => rest);
      download(new Blob([JSON.stringify(copy, null, 2) + '\n'], { type: 'application/json;charset=utf-8' }), 'idea1_annotations_' + stamp() + '.json');
    } catch (e) { notify('保存失败：' + e.message, true); }
  });
  $('exportHtml').addEventListener('click', () => {
    try {
      const copy = C.validate(state, data), root = document.documentElement.cloneNode(true);
      root.querySelector('#saved-state').textContent = C.scriptJSON(copy);
      root.querySelector('#audio').removeAttribute('src');
      root.querySelector('#notice').hidden = true;
      download(new Blob(['<!doctype html>\n' + root.outerHTML], { type: 'text/html;charset=utf-8' }), 'idea1_annotations_' + stamp() + '.html');
    } catch (e) { notify('保存完整 HTML 失败：' + e.message, true); }
  });
  $('importJson').addEventListener('click', () => $('importFile').click());
  $('importFile').addEventListener('change', async () => {
    const file = $('importFile').files[0];
    if (!file) return;
    try {
      if (file.size > 10 * 1024 * 1024) throw new Error('JSON 超过 10 MB，请选择本页保存的标注 JSON。');
      const imported = C.validate(JSON.parse(await file.text()), data);
      if (hasAnswers(state) && !window.confirm('导入会替换当前页面的标注进度（不会合并）。如当前有需要保留的内容，请先取消并保存 JSON。现在替换吗？')) return;
      state = imported; state.updated_at = new Date().toISOString(); dirty = true;
      index = cases.findIndex(c => c.candidate_id === state.last_candidate_id);
      // Explicit import is a user-selected replacement of the local draft.
      try { knownStored = localStorage.getItem(key); storageBlocked = false; } catch (_) { storageBlocked = true; }
      persist(); render(); notify('已导入并校验标注。旧版判断和备注会完整保留；旧版已确认项标为“待补充”，填完新增字段即可重新确认。');
    } catch (e) { notify('导入失败，当前标注保持不变：' + e.message, true); }
    finally { $('importFile').value = ''; }
  });
  // Saved HTML contains rendered controls; rebuild them without duplication.
  $('tags').replaceChildren();
  for (const tag of C.tags) {
    const label = document.createElement('label'), box = document.createElement('input');
    box.type = 'checkbox'; box.value = tag; box.addEventListener('change', edit);
    label.append(box, document.createTextNode(tag)); $('tags').append(label);
  }
  $('audibility').addEventListener('change', edit);
  $('reviewed').addEventListener('change', edit);
  $('notes').addEventListener('input', edit);
  for (const k of Object.keys(C.detailChoices)) $(k).addEventListener('change', edit);
  for (const k of C.detailText) $(k).addEventListener('input', edit);
  $('annotator').addEventListener('input', () => {
    state.annotator = $('annotator').value; state.updated_at = new Date().toISOString(); dirty = true; persist();
  });
  $('filter').addEventListener('change', progress); $('search').addEventListener('input', progress);
  $('previous').addEventListener('click', () => go(index - 1)); $('next').addEventListener('click', () => go(index + 1));
  $('confirm').addEventListener('click', confirm);
  $('speed').addEventListener('change', () => { $('audio').playbackRate = Number($('speed').value); });
  $('replay').addEventListener('click', () => { $('audio').currentTime = 0; $('audio').play().catch(e => notify('无法播放：' + e.message, true)); });
  $('audio').addEventListener('error', () => notify('音频未能播放。请将完整 HTML 下载到本机，用 Chrome、Edge 或 Firefox 打开；不要只打开 Markdown/VS Code 预览。', true));
  document.addEventListener('keydown', e => {
    if (['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON', 'AUDIO', 'SUMMARY'].includes(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === 'ArrowRight') { e.preventDefault(); go(index + 1); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); go(index - 1); }
    else if (e.code === 'Space') {
      e.preventDefault();
      if ($('audio').paused) $('audio').play().catch(err => notify(err.message, true)); else $('audio').pause();
    }
  });
  window.addEventListener('beforeunload', e => { if (dirty) { e.preventDefault(); e.returnValue = ''; } });
  render();
  $('storageStatus').textContent = storageBlocked ? '自动暂存不可用，请下载文件保存' : '修改后自动暂存到本机浏览器';
})();
