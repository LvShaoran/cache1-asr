/* Pure annotation data rules, shared by the page and offline checks. */
(function (root) {
  'use strict';
  const choices = [null, 'YES', 'NO', 'UNCERTAIN'];
  const audibilities = [null, 'CLEAR', 'PARTIAL', 'UNINTELLIGIBLE'];
  const tags = ['普通词', '近音', '声调差异', '完全同音异形', '数字或金额', '否定', '人名', '机构名', '专业术语', '方言', '低音质或噪声', '其他'];
  const detailChoices = {
    accent_present: choices, needs_context: choices, needs_external_identity: choices,
    name_homophone_ambiguity: choices, second_review_required: choices,
    annotator_confidence: [null, 'HIGH', 'MEDIUM', 'LOW'],
  };
  const detailText = ['heard_content', 'heard_pronunciation', 'accent_description', 'second_review_reason'];
  const own = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
  function emptyDetails() {
    return Object.fromEntries([...Object.keys(detailChoices).map(k => [k, null]), ...detailText.map(k => [k, ''])]);
  }
  function blank() {
    return { reference_supported: null, hypothesis_supported: null, audio_support: null,
      audibility: null, tags: [], notes: '', reviewed_audio: false, status: 'draft', updated_at: null,
      ...emptyDetails() };
  }
  function derive(r, h) {
    if (r === null || h === null) return null;
    if (r === 'UNCERTAIN' || h === 'UNCERTAIN') return 'UNCERTAIN';
    return r === 'YES' ? (h === 'YES' ? 'BOTH_COMPATIBLE' : 'REFERENCE_ONLY') :
      (h === 'YES' ? 'HYPOTHESIS_ONLY' : 'NEITHER_COMPATIBLE');
  }
  function sideFor(aSide, letter) {
    if (!['reference', 'hypothesis'].includes(aSide) || !['A', 'B'].includes(letter)) throw new Error('候选顺序无效。');
    return letter === 'A' ? aSide : (aSide === 'reference' ? 'hypothesis' : 'reference');
  }
  function basicReady(a) {
    return a.reference_supported !== null && a.hypothesis_supported !== null &&
      a.audibility !== null && a.reviewed_audio;
  }
  function ready(a) {
    return basicReady(a) && Object.keys(detailChoices).every(k => detailChoices[k].includes(a[k]) && a[k] !== null);
  }
  function fresh(dataset) {
    return { schema_version: '1.1.0', dataset_id: dataset.dataset_id,
      annotation_scope: 'highlighted_difference', annotator: '', updated_at: null,
      last_candidate_id: dataset.cases[0].candidate_id, annotations: {} };
  }
  function validTime(t) { return t === null || (typeof t === 'string' && Number.isFinite(Date.parse(t))); }
  function validate(state, dataset) {
    function need(test, message) { if (!test) throw new Error(message); }
    need(state && typeof state === 'object' && !Array.isArray(state), '标注文件必须是 JSON 对象。');
    need(['1.0.0', '1.1.0'].includes(state.schema_version), '不支持的标注文件版本。');
    const legacy = state.schema_version === '1.0.0';
    need(state.dataset_id === dataset.dataset_id, '这份标注不属于当前样本清单，无法导入。');
    need(state.annotation_scope === 'highlighted_difference', '标注范围不一致。');
    need(typeof state.annotator === 'string' && state.annotator.length <= 300, '标注人字段无效。');
    need(validTime(state.updated_at), '保存时间无效。');
    const ids = new Set(dataset.cases.map(c => c.candidate_id));
    need(ids.has(state.last_candidate_id), '当前样本编号无效。');
    need(state.annotations && typeof state.annotations === 'object' && !Array.isArray(state.annotations), '缺少 annotations 对象。');
    for (const [id, a] of Object.entries(state.annotations)) {
      need(ids.has(id), '标注含未知样本：' + id);
      need(a && typeof a === 'object' && !Array.isArray(a), '单条标注格式错误。');
      need(choices.includes(a.reference_supported) && choices.includes(a.hypothesis_supported), '候选支持判断无效。');
      need(a.audio_support === derive(a.reference_supported, a.hypothesis_supported), '支持标签与两侧判断不一致：' + id);
      need(audibilities.includes(a.audibility), '音质判断无效。');
      need(Array.isArray(a.tags) && a.tags.every(t => tags.includes(t)) && new Set(a.tags).size === a.tags.length, '现象标签无效。');
      need(typeof a.notes === 'string' && a.notes.length <= 20000, '备注无效或过长。');
      need(typeof a.reviewed_audio === 'boolean', '听音复核字段无效。');
      need((legacy ? ['draft', 'confirmed'] : ['draft', 'confirmed', 'needs_supplement']).includes(a.status) && validTime(a.updated_at), '标注状态或时间无效。');
      if (!legacy) {
        for (const [k, allowed] of Object.entries(detailChoices)) need(allowed.includes(a[k]), '补充判断无效：' + k);
        for (const k of detailText) need(typeof a[k] === 'string' && a[k].length <= 20000, '补充文字无效：' + k);
      }
      need(a.status !== 'confirmed' || (legacy ? basicReady(a) : ready(a)), '已确认样本缺少听音复核或必填判断：' + id);
    }
    // Return a clean copy; ignore extra file metadata rather than executing it.
    const result = fresh(dataset);
    for (const k of ['annotator', 'updated_at', 'last_candidate_id']) result[k] = state[k];
    for (const [id, a] of Object.entries(state.annotations)) {
      const clean = blank();
      for (const k of Object.keys(clean)) {
        if (legacy && own(emptyDetails(), k)) continue;
        need(own(a, k), '标注缺少字段：' + k); clean[k] = a[k];
      }
      // Keep earlier judgments and notes; only request the newly added fields.
      if (legacy && clean.status === 'confirmed') clean.status = 'needs_supplement';
      result.annotations[id] = clean;
    }
    return JSON.parse(JSON.stringify(result));
  }
  function scriptJSON(value) {
    return JSON.stringify(value).replace(/</g, '\\u003c').replace(/\u2028/g, '\\u2028').replace(/\u2029/g, '\\u2029');
  }
  const api = { tags, detailChoices, detailText, blank, derive, sideFor, ready, fresh, validate, scriptJSON };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.AnnotationCore = api;
})(typeof globalThis === 'undefined' ? this : globalThis);
