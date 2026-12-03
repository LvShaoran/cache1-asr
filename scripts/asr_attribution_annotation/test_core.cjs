'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const C = require('./core.js');
const data = { dataset_id: 'fixture', cases: [{ candidate_id: 'one' }, { candidate_id: 'two' }] };
const values = [null, 'YES', 'NO', 'UNCERTAIN'];
const expected = [
  [null, null, null, null],
  [null, 'BOTH_COMPATIBLE', 'REFERENCE_ONLY', 'UNCERTAIN'],
  [null, 'HYPOTHESIS_ONLY', 'NEITHER_COMPATIBLE', 'UNCERTAIN'],
  [null, 'UNCERTAIN', 'UNCERTAIN', 'UNCERTAIN'],
];
values.forEach((r, i) => values.forEach((h, j) => assert.equal(C.derive(r, h), expected[i][j])));
const state = C.fresh(data);
state.annotations.one = { ...C.blank(), reference_supported: 'YES', hypothesis_supported: 'NO',
  audio_support: 'REFERENCE_ONLY', audibility: 'CLEAR', reviewed_audio: true, status: 'confirmed',
  accent_present: 'UNCERTAIN', needs_context: 'NO', needs_external_identity: 'YES',
  name_homophone_ambiguity: 'NO', second_review_required: 'YES', annotator_confidence: 'MEDIUM',
  heard_content: '实际听到的词', heard_pronunciation: 'shi2 ji4', accent_description: '地区不确定',
  second_review_reason: '请确认方言读音',
  notes: '中文备注，换行\n</script><script>alert(1)</script>', updated_at: '2026-11-15T04:00:00Z' };
state.annotations.two = { ...C.blank(), hypothesis_supported: 'UNCERTAIN', notes: '草稿' };
const restored = C.validate(JSON.parse(JSON.stringify(state)), data);
assert.deepEqual(restored, state);
assert.equal(restored.annotations.two.audio_support, null);
function invalid(edit, pattern) {
  const copy = structuredClone(state); edit(copy);
  assert.throws(() => C.validate(copy, data), pattern);
  assert.equal(state.annotations.one.audio_support, 'REFERENCE_ONLY');
}
invalid(s => { s.dataset_id = 'different'; }, /样本清单/);
invalid(s => { s.annotations.unknown = C.blank(); }, /未知样本/);
invalid(s => { s.annotations.one.audio_support = 'HYPOTHESIS_ONLY'; }, /不一致/);
invalid(s => { s.annotations.one.reviewed_audio = false; }, /听音复核/);
invalid(s => { s.annotations.one.reference_supported = null; s.annotations.one.audio_support = null; }, /必填判断/);
invalid(s => { s.annotations.one.tags = ['unknown']; }, /标签无效/);
invalid(s => { s.annotations.one.annotator_confidence = 0.98; }, /补充判断无效/);
invalid(s => { s.annotations.one.needs_context = null; }, /必填判断/);
invalid(s => { s.annotations.one.heard_pronunciation = 123; }, /补充文字无效/);
assert.equal(C.ready(C.blank()), false);
for (const aSide of ['reference', 'hypothesis']) {
  const a = C.blank();
  for (const letter of ['A', 'B']) {
    const side = C.sideFor(aSide, letter);
    a[side + '_supported'] = side === 'reference' ? 'YES' : 'NO';
  }
  assert.equal(C.derive(a.reference_supported, a.hypothesis_supported), 'REFERENCE_ONLY');
  assert.notEqual(C.sideFor(aSide, 'A'), C.sideFor(aSide, 'B'));
}
const legacy = structuredClone(state); legacy.schema_version = '1.0.0';
for (const a of Object.values(legacy.annotations)) {
  for (const k of [...Object.keys(C.detailChoices), ...C.detailText]) delete a[k];
}
const migrated = C.validate(legacy, data);
assert.equal(migrated.schema_version, '1.1.0');
assert.equal(migrated.annotations.one.status, 'needs_supplement');
assert.equal(migrated.annotations.one.reference_supported, 'YES');
assert.equal(migrated.annotations.one.audio_support, 'REFERENCE_ONLY');
assert.equal(migrated.annotations.one.notes, state.annotations.one.notes);
assert.equal(migrated.annotations.one.needs_context, null);
assert.equal(migrated.annotations.two.status, 'draft');
assert.deepEqual(C.validate(migrated, data), migrated);
// Identity ambiguity does not override genuine acoustic compatibility.
const homophone = { ...state.annotations.one, hypothesis_supported: 'YES',
  audio_support: 'BOTH_COMPATIBLE', name_homophone_ambiguity: 'YES' };
const withHomophone = { ...state, annotations: { one: homophone } };
assert.equal(C.validate(withHomophone, data).annotations.one.audio_support, 'BOTH_COMPATIBLE');
const safe = C.scriptJSON(state);
assert(!safe.includes('<'));
assert.deepEqual(JSON.parse(safe), state);
const browser = {};
vm.runInNewContext(fs.readFileSync(__dirname + '/core.js', 'utf8'), browser);
assert.equal(browser.AnnotationCore.derive('NO', 'YES'), 'HYPOTHESIS_ONLY');
console.log('PASS: 16 support combinations; both A/B orders; all added fields round-trip; v1.0 migration preserves judgments; required fields; identity/acoustic separation; safe HTML snapshot; browser global.');
