"""Deterministic orthographic equivalence, independent of number/semantic rules.

Unknown language means Unicode/width rules only. Chinese phrase variants need
an explicit zh language, and OpenCC t2s is a separate opt-in scoring view.
"""
from functools import lru_cache
from importlib import metadata
import re
import unicodedata


GLYPH_RULE_VERSION = "speech-glyphs-1"
_WIDTH = str.maketrans({**{i: i-0xFEE0 for i in range(0xFF01, 0xFF5F)}, 0x3000: 0x20})
_PUNCTUATION = str.maketrans({'。': '.', '【': '[', '】': ']', '“': '"', '”': '"', '‘': "'", '’': "'"})
# Phrase rules deliberately do not rewrite a standalone 馀 or a surname.
_ZH_PHRASES = {word: word.replace('馀', '余') for word in (
    '馀额', '馀款', '馀量', '馀地', '馀下', '馀生', '馀年', '馀音', '馀兴',
    '其馀', '剩馀', '多馀', '业馀', '富馀', '节馀', '结馀')}
_ZH_PATTERN = re.compile('|'.join(sorted(_ZH_PHRASES, key=lambda s: (-len(s), s))))


def canonical_language(language):
    if language is None:
        return None
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language must be a nonempty language tag or None")
    language = language.strip().lower().replace('_', '-').split('-')[0]
    return {'chinese': 'zh', 'mandarin': 'zh', 'japanese': 'ja', 'korean': 'ko',
            'english': 'en', 'french': 'fr'}.get(language, language)


def validate_glyph_options(language=None, chinese_script="none"):
    language = canonical_language(language)
    if chinese_script not in ("none", "simplified"):
        raise ValueError("chinese_script must be 'none' or 'simplified'")
    if chinese_script != "none" and language != "zh":
        raise ValueError("Chinese script conversion requires explicit language='zh'")
    return language


@lru_cache(maxsize=1)
def _opencc():
    try:
        import opencc
    except ImportError as exc:
        raise ImportError("Chinese script conversion requires opencc-python-reimplemented==0.1.7") from exc
    version = metadata.version('opencc-python-reimplemented')
    if version != '0.1.7':
        raise RuntimeError("OpenCC version differs from the pinned glyph protocol (0.1.7)")
    return opencc.OpenCC('t2s')


def normalize_glyph_text(value, language=None, chinese_script="none", normalize_punctuation=True):
    """Return a scoring view; never rewrite the source or infer its language."""
    if not isinstance(value, str):
        raise TypeError("text must be a string")
    language = validate_glyph_options(language, chinese_script)
    if not isinstance(normalize_punctuation, bool):
        raise ValueError("normalize_punctuation must be a boolean")
    text = unicodedata.normalize('NFC', value)
    text = text.translate(_WIDTH)
    if language == 'ja':
        text = re.sub(r'[\uFF61-\uFF9F]+',
            lambda m: unicodedata.normalize('NFKC', m.group()), text)
    if normalize_punctuation:
        text = text.translate(_PUNCTUATION)
    if chinese_script == 'simplified':
        text = _opencc().convert(text)
    if language == 'zh':
        text = _ZH_PATTERN.sub(lambda m: _ZH_PHRASES[m.group()], text)
    return unicodedata.normalize('NFC', text)
