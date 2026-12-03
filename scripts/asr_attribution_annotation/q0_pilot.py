"""Offline, bounded q0 experiment; never updates production annotations or judges.

Run with the existing qwen3-tts environment. CPU only, no synthesis/downloads.
"""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time
import unicodedata

ROOT = Path('/data/lsr/dataflow/evidence/capacity/asr_audio_evidence_feasibility')
MODEL = '/data/lsr/models/Qwen3-TTS-12Hz-1.7B-CustomVoice'
SOURCE = ROOT / 'idea1_annotations_1-60.json'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def normalize(text):
    return ''.join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith('P'))


def pairs(case):
    """Only the annotated target changes; repeat using the other shared context."""
    result = {}
    spans = {s: normalize(case['span'][s + '_span']) for s in ('reference', 'hypothesis')}
    for base in ('reference', 'hypothesis'):
        a, b = case['span'][base + '_char_range']
        assert case[base][a:b] == case['span'][base + '_span']
        left, right = normalize(case[base][:a]), normalize(case[base][b:])
        result[base + '_context'] = {s: left + spans[s] + right for s in spans}
    return result


def window(case):
    """Cached forced alignment only: approximate diagnostic frame pooling, not truth."""
    record = read(case['source_record_path'])
    assert digest(Path(case['source_record_path']).read_bytes()) == case['source_record_sha256']
    assert case['sed_status'] == 'valid' and record['annotations']['sed']['status'] == 'valid'
    sides = {'reference': record['references'][0]['reference_alignment'],
             'hypothesis': record['segments'][0]['asr_alignment']}
    times = []
    reasons = []
    for side, alignment in sides.items():
        if alignment['status'] != 'valid':
            return {'available': False, 'reason': 'invalid alignment'}
        items = alignment['items']
        if any(len(normalize(i['text'])) != 1 for i in items):
            return {'available': False, 'reason': 'alignment is not one character per item'}
        if ''.join(normalize(i['text']) for i in items) != normalize(case[side]):
            return {'available': False, 'reason': 'alignment text coverage mismatch'}
        a, b = case['span'][side + '_char_range']
        start, end = len(normalize(case[side][:a])), len(normalize(case[side][:b]))
        if start == end:
            chosen = items[max(0, start - 1):min(len(items), start + 1)]
            reasons.append(side + ': empty side uses adjacent characters')
        else:
            chosen = items[start:end]
        if not chosen:
            return {'available': False, 'reason': 'empty timestamp window'}
        times.extend((float(i['start_seconds']), float(i['end_seconds'])) for i in chosen)
    start = max(0.0, min(a for a, b in times) - .16)
    end = min(case['duration_sec'], max(b for a, b in times) + .16)
    if end <= start:
        return {'available': False, 'reason': 'non-positive interval'}
    return {'available': True, 'seconds': [start, end], 'padding_seconds': .16,
            'source': 'cached_dual_forced_alignment_union', 'notes': reasons,
            'limitations': '80ms nominal token grid; tokenizer receptive field/delay not calibrated; diagnostic only'}


def prepare(source=SOURCE, expected_count=60, reuse_run=None):
    raw = source.read_bytes()
    state = json.loads(raw)
    rows = [json.loads(line) for line in (ROOT / 'annotation_candidates.jsonl').read_text().splitlines()]
    by_id = {r['candidate_id']: r for r in rows}
    exported = {c['candidate_id']: c for c in state['cases']}
    assert state['schema_version'] == '1.1.0' and state['annotation_scope'] == 'highlighted_difference'
    assert state['source_sha256'] == digest((ROOT / 'annotation_candidates.jsonl').read_bytes())
    dataset_id = digest(json.dumps({'source_sha256': state['source_sha256'],
        'audio_sha256': [exported[r['candidate_id']]['audio_sha256'] for r in rows],
        'order': 'annotation-order-v1', 'scope': 'highlighted_difference'}, sort_keys=True).encode())
    assert state['dataset_id'] == dataset_id
    cases = []
    for index, original in enumerate(rows):
        cid = original['candidate_id']
        if cid not in state['annotations']:
            continue
        gold = state['annotations'][cid]
        c = by_id[cid]
        for key in ('reference', 'hypothesis', 'span', 'audio_path', 'recording_id'):
            assert c[key] == exported[cid][key]
        audio_hash = digest(Path(c['audio_path']).read_bytes())
        assert audio_hash == exported[cid]['audio_sha256']
        assert gold['status'] != 'confirmed' or gold['reviewed_audio']
        r, h = gold['reference_supported'], gold['hypothesis_supported']
        derived = None if None in (r, h) else 'UNCERTAIN' if 'UNCERTAIN' in (r, h) else {
            ('YES', 'NO'): 'REFERENCE_ONLY', ('NO', 'YES'): 'HYPOTHESIS_ONLY',
            ('YES', 'YES'): 'BOTH_COMPATIBLE', ('NO', 'NO'): 'NEITHER_COMPATIBLE'}[(r, h)]
        assert derived == gold['audio_support']
        cases.append({**c, 'page_index': index + 1, 'audio_sha256': audio_hash, 'gold': gold,
                      'controlled_pairs': pairs(c), 'diagnostic_window': window(c)})
    assert len(cases) == expected_count and 1 <= expected_count <= 200
    protocol = {
        'version': 'q0-human-annotation-exploratory-v2', 'annotation_sha256': digest(raw),
        'annotation_path': str(source.resolve()), 'gold_inclusion': 'confirmed only; drafts scored but excluded from metrics',
        'dataset_id': dataset_id, 'scorer_sha256': digest(Path(__file__).read_bytes()),
        'model': MODEL, 'model_config_sha256': digest(Path(MODEL, 'config.json').read_bytes()),
        'score': 'q0_mean_nll_raw3072_logits', 'speaker': 'Vivian', 'language': 'Chinese',
        'instruction': '', 'non_streaming': True, 'dtype': 'float32', 'device': 'cpu', 'threads': 2,
        'include_eos': False, 'condition_history': 'all_16_ground_truth_codebooks',
        'normalization': 'remove Unicode punctuation and whitespace only; preserve all lexical differences',
        'primary_scope': 'full_original_audio; full_sentence_controlled_pair; reference_common_context',
        'sensitivity': 'hypothesis_common_context; no extra forward when identical to primary',
        'secondary_scope': 'same full forward, mean over cached dual alignment union + 160ms padding',
        'predeclared_margin_grid': [0, .01, .03, .05, .1, .2],
        'margin_policy': 'abs(hypothesis_nll-reference_nll)>margin gives preference, otherwise abstain; never infer BOTH from tie',
        'analysis': 'descriptive only; no calibrated five-way predictions or held-out performance claims',
        'human_gold': 'single annotator; preserve uncertain, review flags and all original answers',
        'third_question': 'describe available confirmed NEITHER; no calibrated threshold; audibility and accent are proxies only, not OOD/noise gold',
        'bootstrap': 'speaker-cluster resampling, seed 20261116, 5000 replicates',
        'limit': expected_count, 'count': len(cases),
        'reuse_run': str(reuse_run.resolve()) if reuse_run else None,
    }
    run_id = digest(json.dumps(protocol, sort_keys=True).encode())[:20]
    out = ROOT / 'q0_annotation_pilot' / 'runs' / run_id
    out.mkdir(parents=True, exist_ok=True)
    for name, value in [('protocol.json', protocol), ('manifest.json', cases)]:
        if (out / name).exists():
            assert read(out / name) == value
        else:
            write(out / name, value)
    if not (out / 'annotations.input.json').exists():
        (out / 'annotations.input.json').write_bytes(raw)
        (out / 'scorer_snapshot.py').write_bytes(Path(__file__).read_bytes())
    if reuse_run:
        reuse_scores(out, reuse_run)
    write(ROOT / 'q0_annotation_pilot' / 'latest.json', {'run_id': run_id, 'path': str(out)})
    return out


def reuse_scores(out, previous):
    """Reuse measurements only if scoring code, conditions and exact inputs match."""
    old_protocol, new_protocol = read(previous / 'protocol.json'), read(out / 'protocol.json')
    for key in ('model', 'model_config_sha256', 'score', 'speaker', 'language', 'instruction',
                'non_streaming', 'dtype', 'device', 'threads', 'include_eos', 'condition_history',
                'normalization', 'primary_scope', 'secondary_scope', 'sensitivity'):
        assert old_protocol[key] == new_protocol[key], ('scoring condition changed', key)
    def relevant(source):
        return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(source).body
                if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in ('Scorer', 'normalize', 'pairs', 'window')}
    assert relevant((previous / 'scorer_snapshot.py').read_text()) == relevant(Path(__file__).read_text())
    old_artifacts = read(previous / 'artifacts.json')
    for name in ('scores.jsonl', 'manifest.json', 'scorer_snapshot.py', 'environment.json', 'protocol.json'):
        assert digest((previous / name).read_bytes()) == old_artifacts[name]['sha256'], ('old artifact changed', name)
    old_manifest = {c['candidate_id']: c for c in read(previous / 'manifest.json')}
    new_manifest = {c['candidate_id']: c for c in read(out / 'manifest.json')}
    old_scores = [json.loads(l) for l in (previous / 'scores.jsonl').read_text().splitlines()]
    assert len(old_scores) == len({s['candidate_id'] for s in old_scores})
    selected = []
    for s in old_scores:
        cid = s['candidate_id']
        if cid not in new_manifest:
            continue
        for key in ('audio_sha256', 'controlled_pairs', 'diagnostic_window', 'source_record_sha256'):
            assert old_manifest[cid][key] == new_manifest[cid][key], ('changed input', cid, key)
        assert s['audio_sha256'] == new_manifest[cid]['audio_sha256']
        selected.append(s)
    current_path = out / 'scores.jsonl'
    if current_path.exists():
        current = {s['candidate_id']: s for s in map(json.loads, current_path.read_text().splitlines())}
        for s in selected:
            assert current.get(s['candidate_id']) == s
    else:
        current_path.write_text(''.join(json.dumps(s, ensure_ascii=False) + '\n' for s in selected))
    write(out / 'reuse.json', {'source_run': str(previous), 'source_scores_sha256': digest((previous / 'scores.jsonl').read_bytes()),
          'count': len(selected), 'candidate_ids': [s['candidate_id'] for s in selected],
          'verified': ['scorer AST identity', 'fixed conditions', 'input texts and audio hashes', 'diagnostic windows', 'old artifacts hashes']})


class Scorer:
    def __init__(self):
        import torch
        from qwen_tts import Qwen3TTSModel
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        self.torch = torch
        self.wrapper = Qwen3TTSModel.from_pretrained(MODEL, device_map='cpu',
                            dtype=torch.float32, attn_implementation='eager', local_files_only=True)
        self.wrapper.model.eval()
        self.talker = self.wrapper.model.talker
        self.tokenizer = self.wrapper.model.speech_tokenizer
        self.cache = {}

    def encode(self, path):
        with self.torch.inference_mode():
            codes = self.tokenizer.encode(str(path)).audio_codes[0].long().cpu()
        assert codes.ndim == 2 and codes.shape[1] == 16 and codes.shape[0] > 1
        assert 0 <= codes.min() and codes.max() < 2048
        return codes

    def prefix(self, text):
        if text in self.cache:
            return self.cache[text]
        captured = {}
        class Captured(Exception):
            pass
        def capture(**kwargs):
            captured.update(kwargs)
            raise Captured()
        original = self.talker.generate
        self.talker.generate = capture
        try:
            self.wrapper.generate_custom_voice(text=text, language='Chinese', speaker='Vivian',
                                               instruct='', non_streaming_mode=True)
        except Captured:
            pass
        finally:
            self.talker.generate = original
        assert captured and captured['inputs_embeds'].shape[0] == 1
        assert captured['attention_mask'].min() == 1
        assert captured['trailing_text_hidden'].shape[1] == 1
        result = (captured['inputs_embeds'], captured['tts_pad_embed'])
        self.cache[text] = result
        return result

    def score(self, text, codes, return_logits=False):
        torch = self.torch
        started = time.perf_counter()
        with torch.inference_mode():
            prefix, pad = self.prefix(text)
            history = self.talker.get_input_embeddings()(codes[:-1, 0])
            for q in range(1, 16):
                history = history + self.talker.code_predictor.get_input_embeddings()[q - 1](codes[:-1, q])
            history = history.unsqueeze(0) + pad
            embeds = torch.cat((prefix, history), dim=1)
            length, frames = prefix.shape[1], codes.shape[0]
            # This is always the prefill branch; no sampled residual codes are used.
            output = self.talker(inputs_embeds=embeds,
                attention_mask=torch.ones(embeds.shape[:2], dtype=torch.long), use_cache=False,
                output_hidden_states=False, output_attentions=False)
            logits = output.logits[:, length - 1:length - 1 + frames, :].float()
            assert tuple(logits.shape) == (1, frames, 3072)
            nll = -logits.log_softmax(-1).gather(-1, codes[:, 0][None, :, None]).squeeze(0).squeeze(-1)
            assert torch.isfinite(nll).all()
            result = {'text': text, 'q0_nll_mean': nll.mean().item(), 'q0_nll_sum': nll.sum().item(),
                      'q0_nll_per_frame': nll.tolist(), 'prefix_length': length, 'target_frames': frames,
                      'target_logits_shape': list(logits.shape), 'seconds': time.perf_counter() - started}
            if return_logits:
                return result, logits.clone()
            return result

    def self_test(self):
        """Reproduce independent previous real-weight probe and causal positions."""
        rows = [json.loads(l) for l in (ROOT / 'annotation_candidates.jsonl').read_text().splitlines()]
        # The original probe recording need not belong to the current selected 120.
        paths = list((ROOT.parent / 'kespeech_mirror_test/evaluation/batches').glob('*/recordings/*.json'))
        old = None
        for path in paths:
            obj = read(path)
            if obj['recording_id'] == '1000066_738fa1d7':
                old = obj['segments'][0]['audio_path']
                break
        assert old
        codes = self.encode(old)
        expected = read(ROOT / 'homophone_control_probe.json')['cases']
        results = []
        for e in expected:
            r = self.score(e['text'], codes)
            error = abs(r['q0_nll_mean'] - e['q0_nll_mean'])
            assert error < 1e-4, (error, r['q0_nll_mean'], e)
            results.append({'text': e['text'], 'nll': r['q0_nll_mean'], 'previous': e['q0_nll_mean'], 'error': error})
        _, full = self.score(expected[0]['text'], codes, return_logits=True)
        _, short = self.score(expected[0]['text'], codes[:4], return_logits=True)
        err = (full[:, :4] - short).abs().max().item()
        assert err < 1e-3, err
        changed = codes.clone()
        changed[4:] = (changed[4:] + 31) % 2048
        _, future = self.score(expected[0]['text'], changed, return_logits=True)
        future_err = (full[:, :5] - future[:, :5]).abs().max().item()
        assert future_err < 1e-3, future_err
        return {'previous_real_weight_probe': results, 'short_prefix_logits_max_error': err,
                'future_tokens_changed_first_5_logits_max_error': future_err,
                'mask': 'only T target q0 tokens; exclude all prefix/pad/speaker/EOS', 'passed': True}


def run(out):
    started = time.perf_counter()
    assert read(out / 'protocol.json')['scorer_sha256'] == digest(Path(__file__).read_bytes())
    cases = read(out / 'manifest.json')
    results_path = out / 'scores.jsonl'
    done = {r['candidate_id'] for r in map(json.loads, results_path.read_text().splitlines())} if results_path.exists() else set()
    initial_done = len(done)
    status = {'status': 'loading', 'done': len(done), 'total': len(cases), 'reused_or_resumed': initial_done}
    write(out / 'status.json', status)
    scorer = Scorer()
    if read(out / 'protocol.json').get('reuse_run'):
        old_env = read(Path(read(out / 'protocol.json')['reuse_run']) / 'environment.json')
        import transformers
        assert old_env['torch'] == scorer.torch.__version__ and old_env['transformers'] == transformers.__version__
        assert old_env['model_source_sha256'] == digest(Path(__import__('inspect').getfile(type(scorer.talker))).read_bytes())
    write(out / 'self_test.json', scorer.self_test())
    print('self_test passed', flush=True)
    import torch
    import transformers
    write(out / 'environment.json', {'torch': torch.__version__, 'transformers': transformers.__version__,
        'device': 'cpu', 'threads': torch.get_num_threads(), 'pid': os.getpid(),
        'model_source_sha256': digest(Path(__import__('inspect').getfile(type(scorer.talker))).read_bytes())})
    for case in cases:
        cid = case['candidate_id']
        if cid in done:
            continue
        codes = scorer.encode(case['audio_path'])
        unique = {}
        contexts = {}
        for name, pair in case['controlled_pairs'].items():
            contexts[name] = {}
            for side, text in pair.items():
                if text not in unique:
                    unique[text] = scorer.score(text, codes)
                score = dict(unique[text])
                win = case['diagnostic_window']
                if win['available']:
                    a, b = win['seconds']
                    # Nominal 80ms cells intersecting the common audio window.
                    first, last = max(0, math.floor(a / .08)), min(len(codes), math.ceil(b / .08))
                    vals = score['q0_nll_per_frame'][first:last]
                    score['window_frame_indices'] = [first, last]
                    score['window_mean_nll'] = sum(vals) / len(vals) if vals else None
                else:
                    score['window_mean_nll'] = None
                contexts[name][side] = score
        item = {'candidate_id': cid, 'audio_sha256': case['audio_sha256'], 'contexts': contexts,
                'audio_support_prediction': None, 'calibrated': False,
                'token_codes_sha256': digest(codes.numpy().tobytes()), 'codes': codes.tolist()}
        with results_path.open('a') as f:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            f.flush()
            os.fsync(f.fileno())
        done.add(cid)
        status = {'status': 'running', 'done': len(done), 'total': len(cases), 'last_candidate_id': cid,
                  'reused_or_resumed': initial_done, 'newly_scored': len(done) - initial_done,
                  'elapsed_seconds': time.perf_counter() - started,
                  'peak_rss_gib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2}
        write(out / 'status.json', status)
        print(json.dumps(status), flush=True)
    status['status'] = 'completed'
    write(out / 'status.json', status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--annotations', type=Path, default=SOURCE)
    parser.add_argument('--expected-count', type=int, default=60)
    parser.add_argument('--reuse-run', type=Path)
    args = parser.parse_args()
    for key, value in {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                       'HF_HOME': '/data/lsr/.cache/huggingface', 'TMPDIR': '/data/lsr/tmp',
                       'NUMBA_CACHE_DIR': '/data/lsr/.cache/numba', 'OMP_NUM_THREADS': '2',
                       'MKL_NUM_THREADS': '2', 'CUDA_VISIBLE_DEVICES': ''}.items():
        os.environ[key] = value
    destination = prepare(args.annotations, args.expected_count, args.reuse_run)
    print(destination, flush=True)
    if not args.prepare_only:
        run(destination)
