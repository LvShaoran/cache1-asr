"""Deterministic benchmark segmentation, reference coverage and metric counts.

No model calls, dataset paths or score-based boundary selection live here.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from dataflow.utils.speech.input_protocol import union as union
from dataflow.utils.speech.metrics import token_counts

from dataflow.utils.speech.error_rates import normalize_text, character_tokens, SCORING_RULE_VERSION


STRATEGIES = {
    "provided_segments",
    "target_speaker_scope",
    "target_scope",
    "mixed_meeting_pauses",
    "provided_scope",
}
BENCHMARK_LANGUAGES = {"zh", "en", "fr"}
PAUSE_RULES = dict(
    min_gap_seconds=0.4,
    energy_drop_db=-6,
    long_gap_seconds=1.5,
    earliest_cut_seconds=5,
    preferred_min_seconds=15,
    maximum_seconds=25,
    fallback="minimum 80ms energy on 40ms grid in 20–25s",
    speaker_sed_changes="annotation_only",
)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def reliable_pauses(wave, vad, sr=16000):
    """Port of the frozen AISHELL-4 pause experiment; VAD uses sample indices."""
    candidates = []
    for left, right in zip(vad, vad[1:]):
        a, b = left[1], right[0]
        if b - a < 0.4 * sr:
            continue
        mid = round((a + b) / 2)
        center = wave[
            max(0, mid - round(0.1 * sr)) : min(len(wave), mid + round(0.1 * sr))
        ]
        speech = np.concatenate(
            [wave[max(left[0], a - 2 * sr) : a], wave[b : min(right[1], b + 2 * sr)]]
        )
        if not len(center) or len(speech) < round(0.1 * sr):
            continue
        frame = round(0.02 * sr)
        powers = np.mean(
            speech[: len(speech) // frame * frame].reshape(-1, frame).astype("float64")
            ** 2,
            axis=1,
        )
        power = float(np.median(powers))
        gap_power = float(np.mean(center.astype("float64") ** 2))
        db = 10 * math.log10(max(gap_power, 1e-15) / max(power, 1e-15))
        candidates.append(
            dict(
                sample=mid,
                gap_seconds=(b - a) / sr,
                energy_ratio_db=db,
                reliable=power > 1e-12 and db <= -6,
            )
        )
    return candidates


def pause_cuts(wave, vad, sr=16000):
    valid = [x for x in reliable_pauses(wave, vad, sr) if x["reliable"]]
    cuts = [0]
    reasons = []
    while cuts[-1] < len(wave):
        start = cuts[-1]
        options = [
            x
            for x in valid
            if start + 5 * sr <= x["sample"] <= min(start + 25 * sr, len(wave) - sr)
        ]
        long = [x for x in options if x["gap_seconds"] >= 1.5]
        target = [x for x in options if x["sample"] >= start + 15 * sr]
        if long:
            cut, reason = long[0]["sample"], "verified_long_pause"
        elif len(wave) - start <= 25 * sr:
            cut, reason = len(wave), "scope_end"
        elif target:
            cut, reason = target[-1]["sample"], "verified_pause_15_to_25s"
        elif options:
            cut, reason = (
                options[-1]["sample"],
                "verified_earlier_pause_avoids_hard_cut",
            )
        else:
            choices = range(start + 20 * sr, start + 25 * sr + 1, round(0.04 * sr))
            cut = min(
                choices,
                key=lambda x: float(
                    np.mean(
                        wave[
                            max(start, x - round(0.04 * sr)) : min(
                                len(wave), x + round(0.04 * sr)
                            )
                        ]
                        ** 2
                    )
                ),
            )
            reason = "length_limit_low_energy_possible_word_cut"
        if not start < cut <= min(start + 25 * sr, len(wave)):
            raise RuntimeError("Invalid pause partition")
        cuts.append(cut)
        reasons.append(reason)
    return [(a, b, reason) for a, b, reason in zip(cuts, cuts[1:], reasons)]


def metric_counts(reference, prediction, language, rules, tokenizer=None, chinese_script="none"):
    if language not in BENCHMARK_LANGUAGES:
        raise ValueError("Benchmark languages are zh/en/fr")
    # French uses whitespace words and preserves accents. The existing number
    # parser is Chinese/English-only (French 'on'/'six' must not become numbers).
    texts = [
        normalize_text(
            x,
            normalize_numbers=rules and language != "fr",
            normalize_glyphs=rules,
            language=language,
            chinese_script=chinese_script if rules and language == "zh" else "none",
        )
        for x in (reference, prediction)
    ]
    if language == "zh":
        if tokenizer is None:
            raise ValueError("Chinese WER requires a fixed jieba tokenizer")
        words = [
            [t for t in tokenizer.cut("".join(x.split()), HMM=False) if t.strip()]
            for x in texts
        ]
    else:
        words = [x.split() for x in texts]
    result = {}
    for name, (a, b) in [("cer", [character_tokens(x) for x in texts]), ("wer", words)]:
        counts = token_counts(a, b)
        result[name] = counts
    return result


def score_pair(reference, prediction, language, tokenizer=None, chinese_script="none"):
    basic = metric_counts(reference, prediction, language, False, tokenizer)
    # Normalize every reference for a consistent corpus denominator, including
    # basic-zero rows. Exact canonical matches take the no-edit fast path above.
    rules = metric_counts(reference, prediction, language, True, tokenizer, chinese_script)
    return dict(
        rule_version=SCORING_RULE_VERSION,
        basic=basic,
        normalized=rules,
        text_status="basic_match"
        if all(basic[m]["errors"] == rules[m]["errors"] == 0 for m in basic)
        else "rules_match"
        if all(rules[m]["errors"] == 0 for m in rules)
        else "residual_difference",
    )
