"""Descriptive model diagnostics. No human labels or threshold selection."""
from collections import Counter


def direction(delta, threshold, strict=False):
    abstains = abs(delta) <= threshold if strict else abs(delta) < threshold
    if abstains:
        return 'NONE'
    return 'R' if delta > 0 else 'H'


def summarize(rows, pairs):
    profiles = []
    for meeting in ['ALL'] + sorted({r['meeting_id'] for r in rows}):
        subset = [r for r in rows if meeting == 'ALL' or r['meeting_id'] == meeting]
        valid = [r for r in subset if r['text_meeting']['status'] == 'VALID']
        paired = [p for p in pairs if meeting == 'ALL' or p['meeting_id'] == meeting]
        basis = Counter(r['text_meeting']['basis'] for r in valid)
        repetition = Counter(r['text_meeting']['audio_check'] for r in valid)
        thresholds = []
        for threshold in (1, 2, 3, 4):
            text_directions = Counter(direction(r['text_meeting']['delta'], threshold) for r in valid)
            basis_directions = {}
            for label in ('EXPLICIT_CLUE', 'LANGUAGE_CONSTRAINT', 'NATURALNESS_ONLY', 'NONE'):
                count = Counter(direction(r['text_meeting']['delta'], threshold)
                                for r in valid if r['text_meeting']['basis'] == label)
                basis_directions[label] = {k: count[k] for k in ('R', 'H', 'NONE')}
            transitions = Counter()
            added = removed = reversed_ = unchanged = 0
            for p in paired:
                before = direction(p['target_only_scores'][0] - p['target_only_scores'][1], threshold)
                after = direction(p['meeting_scores'][0] - p['meeting_scores'][1], threshold)
                transitions[before + '->' + after] += 1
                added += before == 'NONE' and after != 'NONE'
                removed += before != 'NONE' and after == 'NONE'
                reversed_ += before != 'NONE' and after != 'NONE' and before != after
                unchanged += before == after
            joint = Counter()
            conflict_repetition = conflict_naturalness = 0
            for r in valid:
                q = r['q0']
                if q['status'] != 'VALID':
                    continue
                t = r['text_meeting']
                td, qd = direction(t['delta'], threshold), direction(q['delta'], .03, True)
                joint[td + '/' + qd] += 1
                if td in ('R', 'H') and qd in ('R', 'H') and td != qd:
                    conflict_repetition += t['audio_check'] != 'NONE'
                    conflict_naturalness += t['basis'] == 'NATURALNESS_ONLY'
            thresholds.append(dict(
                text_threshold=threshold, q0_threshold=.03,
                text_directions={k: text_directions[k] for k in ('R', 'H', 'NONE')},
                basis_directions=basis_directions, joint_text_q0=dict(sorted(joint.items())),
                paired_transitions=dict(sorted(transitions.items())),
                added_direction=added, removed_direction=removed, reversed_direction=reversed_,
                unchanged_direction=unchanged, conflict_repetition_flag=conflict_repetition,
                conflict_naturalness_basis=conflict_naturalness))
        profiles.append(dict(
            meeting_id=meeting, cases=len(subset), text_valid=len(valid), text_invalid_or_pending=len(subset)-len(valid),
            paired_valid=len(paired), paired_planned=sum(r['single_context_control'] for r in subset),
            basis_counts=dict(basis), audio_check_counts=dict(repetition),
            cases_citing_added_context=sum(any(e['outside_target_block'] for e in r['text_meeting']['evidence']) for r in valid),
            cases_citing_future_context=sum(any(e['later_than_asr_clip'] for e in r['text_meeting']['evidence']) for r in valid),
            cases_citing_time_uncertain=sum(any(e['later_than_asr_clip'] is None for e in r['text_meeting']['evidence']) for r in valid),
            thresholds=thresholds))
    return dict(version='meeting-semantic-descriptive-v1', profiles=profiles, human_validated=False,
                interpretation='Counts describe model outputs, including model-assigned basis/repetition labels. '
                               'A direction change or an extra quotation is not evidence of improved accuracy. '
                               'Target-only blocks can contain multiple sentences; transcript views may share errors.')
