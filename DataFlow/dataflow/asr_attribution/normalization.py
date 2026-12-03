"""Evaluation copies only. Every output character maps back to original offsets."""
import unicodedata
from rapidfuzz.distance import Levenshtein


def transform(text, mapping, new_text):
    """Map a replacement span conservatively to all its original characters."""
    result = []
    for tag, a, b, c, d in Levenshtein.opcodes(text, new_text):
        if tag == 'equal':
            result.extend(mapping[a:b])
        else:
            lo = mapping[a][0] if a < len(mapping) else (mapping[-1][1] if mapping else 0)
            hi = mapping[b-1][1] if b > a else lo
            result.extend([[lo, hi] for _ in range(d-c)])
    return result


def normalize(text, config):
    current, mapping, logs = text, [[i, i+1] for i in range(len(text))], []
    def apply(rule, function):
        nonlocal current, mapping
        after = function(current)
        if after == current:
            return
        changes = []
        for tag, a, b, c, d in Levenshtein.opcodes(current, after):
            if tag != 'equal':
                changes.append(dict(before_range=[a,b], after_range=[c,d],
                    original_range=original_range(mapping, a, b), before=current[a:b], after=after[c:d]))
        logs.append(dict(rule_id=rule, version='1', before=current, after=after, changes=changes))
        mapping = transform(current, mapping, after)
        current = after
    if config.normalize_width:
        apply('ascii_fullwidth', lambda s: ''.join(chr(ord(c)-0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E else ' ' if c == '\u3000' else c for c in s))
    if config.lowercase:
        apply('lowercase', str.lower)
    if config.normalize_numbers:
        from dataflow.utils.speech.error_rates import normalize_number_expressions
        apply('number_expressions', normalize_number_expressions)
    if config.remove_punctuation:
        # Preserve punctuation inside numeric values; never turn -5 into 5 or 1.2 into 12.
        def remove(s):
            out = []
            for i, c in enumerate(s):
                numeric = (c in '.,:/-+%' and ((i and s[i-1].isdigit()) or (i+1 < len(s) and s[i+1].isdigit())))
                if not unicodedata.category(c).startswith('P') or numeric:
                    out.append(c)
            return ''.join(out)
        apply('punctuation_except_numeric', remove)
    if config.remove_whitespace:
        # Keep English token boundaries for WER; Chinese whitespace is not lexical.
        apply('whitespace', lambda s: ''.join(s.split()) if config.language == 'zh' else ' '.join(s.split()))
    return dict(text=current, original_char_ranges=mapping, rules=logs)


def original_range(mapping, start, end):
    if start < end:
        return [mapping[start][0], mapping[end-1][1]]
    anchor = mapping[start][0] if start < len(mapping) else (mapping[-1][1] if mapping else 0)
    return [anchor, anchor]


def counts(reference, hypothesis):
    operations = Levenshtein.editops(reference, hypothesis)
    substitutions = sum(x.tag == 'replace' for x in operations)
    deletions = sum(x.tag == 'delete' for x in operations)
    insertions = sum(x.tag == 'insert' for x in operations)
    return dict(errors=len(operations), reference_units=len(reference), substitutions=substitutions,
                deletions=deletions, insertions=insertions,
                rate=len(operations)/len(reference) if reference else None,
                alignment=[dict(operation=t, reference_range=[a,b], hypothesis_range=[c,d])
                           for t,a,b,c,d in Levenshtein.opcodes(reference, hypothesis)])


def metrics(reference, hypothesis, word_tokens, tokenizer_name, normalize_numbers=False, language=None):
    # Use the same punctuation policy as the speech benchmark. Raw metrics
    # means before optional attribution normalization, not punctuation scoring.
    from dataflow.utils.speech.error_rates import normalize_text, character_tokens, SCORING_RULE_VERSION
    def scoring_text(text):
        return normalize_text(text, lowercase=False, remove_punctuation=True,
                              normalize_numbers=normalize_numbers, normalize_glyphs=False, language=language)
    ref, hyp = scoring_text(reference), scoring_text(hypothesis)
    ref_chars, hyp_chars = ''.join(character_tokens(ref)), ''.join(character_tokens(hyp))
    ref_words, hyp_words = word_tokens(ref), word_tokens(hyp)
    return dict(cer=counts(ref_chars, hyp_chars), wer=counts(ref_words, hyp_words),
                word_tokenizer=tokenizer_name,
                character_unit='Unicode code point in scoring_inputs.cer, excluding whitespace',
                scoring_policy=dict(version=SCORING_RULE_VERSION, remove_punctuation=True,
                    normalize_numbers=normalize_numbers, lowercase=False,
                    alignment_coordinates='Zero-based half-open offsets into scoring_inputs; not raw_input or audio time'),
                scoring_inputs=dict(cer=dict(reference=ref_chars,hypothesis=hyp_chars),
                                    wer=dict(reference=ref_words,hypothesis=hyp_words)))
