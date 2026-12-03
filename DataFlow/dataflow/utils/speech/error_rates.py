"""Shared text normalization and error-rate utilities for speech operators."""

import re
import string
from decimal import Decimal, InvalidOperation
from typing import List, Optional

from dataflow.utils.speech.glyphs import normalize_glyph_text, validate_glyph_options

SCORING_RULE_VERSION = "speech-rule-scoring-3"


_ASCII_PUNCTUATION = str.maketrans("", "", string.punctuation)

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}
_TENS_WORDS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
               "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_NUMBER_CONNECTORS = {"and", "point"}
_NUMBER_SCALES = {"hundred": 100, "thousand": 1000, "million": 1000000,
                  "billion": 1000000000}
_NUMBER_UNITS = {"percent": "%", "percentage": "%",
                 "dollar": "$", "dollars": "$", "usd": "$",
                 "pound": "£", "pounds": "£", "euro": "€", "euros": "€", "yuan": "元"}
_NUMERIC_PATTERN = r"[\$€£¥]?-?\d+(?:,\d{3}(?!\d))*(?:\.\d+)?%?"
_NUMERIC_SPAN = re.compile(_NUMERIC_PATTERN)
_OTHER_PUNCTUATION = re.compile(r"[，。！？；：、“”‘’（）【】《》「」、…·]+")

# Numeric spelling only, not general traditional/simplified conversion.
_ZH_DIGITS = dict(zip("零〇一二三四五六七八九", "00123456789"))
_ZH_DIGITS.update(dict(zip("壹贰叁肆伍陆柒捌玖", "123456789")))
_ZH_ALIASES = str.maketrans({'两':'二', '兩':'二', '貳':'贰', '參':'叁',
                           '陸':'陆', '拾':'十', '佰':'百', '仟':'千', '萬':'万', '億':'亿'})
_ZH_CHARS = ''.join(_ZH_DIGITS) + '两兩貳參陸十百千万亿拾佰仟萬億'
_ZH_ATOM = '[' + _ZH_CHARS + '0-9]'
_ZH_RUN = _ZH_ATOM + r'(?:\s*' + _ZH_ATOM + r')*(?:(?:\s*[点點.]\s*)[零〇一二三四五六七八九0-9](?:\s*[零〇一二三四五六七八九0-9])*)?(?:\s*[万萬亿億])?'
_ZH_NUMBER_RE = re.compile(r'(?P<percent>百\s*分\s*之\s*)?(?P<sign>[负負]\s*)?(?P<number>' + _ZH_RUN + ')')
_ZH_SUFFIX = re.compile(r'^(?:个|個|名|位|元|块|塊|岁|歲|年|月|日|号|號|分钟|分鍾|分|秒|小时|小時|天|周|次|件|间|間|本|张|張|辆|輛|公里|千米|米|公斤|千克|克|吨|噸|度|人|户|戶|家|倍|%|％)')
_ZH_NONNUMERIC = re.compile(r'十分(?!钟|鍾)|一日千里|一分为二|一家人|一人之下|一度|十万火急|十萬火急')
# Protect the entire approximate expression before matching its numeric pieces.
# Otherwise 十多万 may become 10多万, or 数十万 may become 数100000.
_ZH_APPROXIMATE = re.compile(
    _ZH_RUN + r'\s*[多余餘馀来來几幾](?:\s*' + _ZH_RUN + r')?'
    + r'|[数數几幾]\s*' + _ZH_RUN
)
_ZH_SPOKEN_RANGE = re.compile(
    r'(?<![' + ''.join(_ZH_DIGITS) + r'两兩貳參陸0-9])'
    + r'[一二三四五六七八九两兩壹贰貳叁參肆伍陆陸柒捌玖]{2,}(?=[十百千万亿拾佰仟萬億])'
)


def _zh_integer(text):
    """Parse explicit place values; reject omitted/ambiguous units such as 一百二."""
    text = text.translate(_ZH_ALIASES)
    if not text:
        return None
    if all(c in _ZH_DIGITS or c.isascii() and c.isdigit() for c in text):
        return ''.join(_ZH_DIGITS.get(c, c) for c in text)
    for unit, scale in (('亿', 100000000), ('万', 10000)):
        if unit in text:
            if text.count(unit) != 1:
                return None
            left, right = text.split(unit)
            a = _zh_integer(left)
            if a is None or int(a) <= 0 or int(a) >= scale:
                return None
            if not right:
                return str(int(a) * scale)
            # 一万二 is ambiguous between 10002 and 12000; require explicit zero/unit.
            if not any(c in right for c in '十百千零〇'):
                return None
            b = _zh_integer(right)
            if b is None or int(b) >= scale:
                return None
            return str(int(a) * scale + int(b))
    total, pending, previous, zero = 0, '', 10000, False
    for c in text:
        if c in _ZH_DIGITS or c.isascii() and c.isdigit():
            digit = _ZH_DIGITS.get(c, c)
            if digit == '0':
                if pending and int(pending) != 0:
                    return None
                zero = True
                pending = ''
            else:
                pending += digit
        elif c in '十百千':
            scale = {'十':10, '百':100, '千':1000}[c]
            if scale >= previous or len(pending) > 1:
                return None
            if not pending and not (c == '十' and (total == 0 or zero)):
                return None
            total += int(pending or '1') * scale
            previous, pending, zero = scale, '', False
        else:
            return None
    if pending:
        if len(pending) != 1 or previous > 10 and not zero:
            return None
        total += int(pending)
    elif zero:
        return None
    return str(total)


def _zh_value(text):
    text = re.sub(r'\s+', '', text).translate(_ZH_ALIASES).replace('點','点')
    if '点' in text or '.' in text:
        multiplier = 1
        if text[-1:] in ('万','亿'):
            multiplier = {'万':10000, '亿':100000000}[text[-1]]
            text = text[:-1]
        parts = re.split(r'[点.]', text)
        if len(parts) != 2:
            return None
        left, right = parts
        a = _zh_integer(left)
        if a is None or not right or any(c not in _ZH_DIGITS and c not in '0123456789' for c in right):
            return None
        b = ''.join(_ZH_DIGITS.get(c,c) for c in right)
        return format(Decimal(a+'.'+b)*multiplier, 'f')
    return _zh_integer(text)


def _normalize_chinese_numbers(value):
    """Conservative numeric spans: context units, digit-by-digit years, standalone values.

    No guess for colloquial ranges (两三/七八), omitted units (一百二),
    or arbitrary ordinary words containing numeral characters.
    """
    protected = [(m.start(), m.end()) for pattern in (_ZH_NONNUMERIC, _ZH_APPROXIMATE)
                 for m in pattern.finditer(value)]

    def convert(match):
        if any(a < match.end() and match.start() < b for a,b in protected):
            return match.group()
        raw = match['number']
        compact = re.sub(r'\s+', '', raw)
        # Only inspect the integer part: 三点四五万 is an exact decimal, 三四万
        # is an ambiguous spoken range, not the digit sequence 34 * 10000.
        # Longer nonzero runs may also be hesitations (两两两万).
        if _ZH_SPOKEN_RANGE.search(re.split(r'[点點.]', compact)[0]):
            return match.group()
        if not any(c in _ZH_CHARS+'点點' for c in compact) and not match['percent'] and not match['sign']:
            return match.group()
        before, after = value[:match.start()].rstrip(), value[match.end():].lstrip()
        if before and (before[-1].isascii() and before[-1].isalnum() or before[-1] in '.点點'):
            return match.group()
        standalone = not before.strip('，。！？；：,.!?;:()（） ') and not after.strip('，。！？；：,.!?;:()（） ')
        pure_digits = all(c in _ZH_DIGITS for c in compact)
        digit_sequence = pure_digits and len(compact) >= 3
        # Two consecutive nonzero spoken digits before a classifier usually mean a range.
        if pure_digits and len(compact) == 2 and all(_ZH_DIGITS[c]!='0' for c in compact):
            return match.group()
        if ('两' in compact or '兩' in compact) and len(compact)>1 and not any(c in compact for c in '十百千万亿拾佰仟萬億点點'):
            return match.group()
        # Explicit large place values remain numeric with surrounding discourse:
        # 嗯，两万 / 预算兩萬吧. Parsing below still rejects 万一、一万二、十十万.
        explicit_large_value = compact.endswith(('万', '萬', '亿', '億')) and len(compact) > 1
        if not (standalone or digit_sequence or explicit_large_value or match['percent'] or _ZH_SUFFIX.match(after)):
            return match.group()
        # Percent suffix is part of the same expression, but a bare "百分" is not a number.
        if compact.endswith('百') and after.startswith('分之'):
            return match.group()
        number = _zh_value(raw)
        if number is None:
            return match.group()
        # Leading zero sequences may be identifiers; retain them rather than erase zeros.
        if '.' not in number and len(number)>1 and number.startswith('0'):
            return match.group()
        return ('-' if match['sign'] else '') + number + ('%' if match['percent'] else '')
    return _ZH_NUMBER_RE.sub(convert, value)


def _canonical_number(value: str, unit: str = "") -> str:
    """Ordinary numeric spelling for comparison; no implementation labels."""
    if re.fullmatch(r"-?0\d+", value):
        number = value  # Leading zeros may identify a code.
    else:
        try:
            number = format(Decimal(value), "f")
            if "." in number:
                number = number.rstrip("0").rstrip(".")
            if Decimal(number) == 0:
                number = "0"
        except (InvalidOperation, ValueError):
            number = str(value)
    return number + unit if unit in ("%", "元") else unit + number


def _remove_punctuation(value: str, preserve_numbers: bool) -> str:
    """Strip sentence punctuation, preserving significant numeric symbols."""
    def plain(text):
        return _OTHER_PUNCTUATION.sub("", text.translate(_ASCII_PUNCTUATION))
    if not preserve_numbers:
        return plain(value)
    output, cursor, previous = [], 0, None
    for match in _NUMERIC_SPAN.finditer(value):
        gap = value[cursor:match.start()]
        # Do not concatenate numeric list items or turn 1。2 into decimal 1.2.
        separators = ''.join(c for c in gap if c in ',;:/，；：。')
        if previous is not None and separators and not plain(gap).strip():
            output.append(separators)
        else:
            output.append(plain(gap))
        output.append(match.group())
        cursor, previous = match.end(), match
    output.append(plain(value[cursor:]))
    return ''.join(output)


def _parse_number_words(words: List[str], start: int):
    """Parse a contiguous English number phrase, returning (end, value)."""
    i = start
    integer = 0
    current = 0
    saw = False
    decimal_digits = []
    decimal_mode = False
    while i < len(words):
        word = words[i]
        if word == "point":
            if not saw or decimal_mode:
                break
            decimal_mode = True
            i += 1
            continue
        if word in _NUMBER_WORDS:
            saw = True
            value = _NUMBER_WORDS[word]
            if decimal_mode:
                decimal_digits.append(str(value))
            else:
                current += value
            i += 1
            continue
        if word in _TENS_WORDS:
            saw = True
            value = _TENS_WORDS[word]
            if decimal_mode:
                # “point twenty five” is interpreted as 25, matching the
                # spelling used by common ASR outputs.
                decimal_digits.extend(str(value))
            else:
                current += value
            i += 1
            continue
        if word == "hundred":
            if not saw or decimal_mode:
                break
            current = max(current, 1) * 100
            i += 1
            continue
        if word in ("thousand", "million", "billion"):
            if not saw or decimal_mode:
                break
            integer += max(current, 1) * _NUMBER_SCALES[word]
            current = 0
            i += 1
            continue
        if word == "and" and saw and not decimal_mode:
            # Consume a conjunction only when it continues the number phrase;
            # in "one and the same" the conjunction is ordinary text.
            next_word = words[i + 1] if i + 1 < len(words) else None
            if next_word in _NUMBER_WORDS or next_word in _TENS_WORDS or next_word in _NUMBER_SCALES:
                i += 1
                continue
        break
    if not saw or (decimal_mode and not decimal_digits):
        return None
    integer += current
    value = str(integer)
    if decimal_mode:
        value += "." + "".join(decimal_digits)
    return i, value


def normalize_number_expressions(value: str) -> str:
    """Canonicalize supported Chinese/English numeric spellings for scoring.

    Enabled by default for project error-rate evaluation. Pass
    normalize_numbers=False to normalize_text/error_rate for strict spelling.
    Chinese uses conservative explicit numeric contexts. Japanese/Korean
    number words and ambiguous Chinese colloquial quantities remain unsupported.
    Only recognized numeric spans are replaced; all other text is preserved.
    """
    value = _normalize_chinese_numbers(value)
    matches = list(re.finditer(
        _NUMERIC_PATTERN + r"|[^\W\d_]+(?:['’][^\W\d_]+)*|[^\s]",
        value,
    ))
    tokens = [match.group().lower() for match in matches]
    output = []
    cursor = 0

    def replace_span(start, end, replacement):
        nonlocal cursor
        output.append(value[cursor:matches[start].start()])
        output.append(replacement)
        cursor = matches[end - 1].end()
    i = 0
    digit_re = re.compile('^' + _NUMERIC_PATTERN + '$')
    while i < len(tokens):
        token = tokens[i]
        # Digit forms, including currency and percent symbols.
        match = digit_re.match(token)
        if match:
            begin = i
            raw = token
            unit = ""
            if raw.startswith(("$", "€", "£", "¥")):
                unit = raw[0]
                raw = raw[1:]
            if raw.endswith("%"):
                unit = "%"
                raw = raw[:-1]
            raw = raw.replace(",", "")
            i += 1
            # Preserve the particular currency/percent unit rather than "money".
            if i < len(tokens) and tokens[i] in _NUMBER_UNITS:
                unit = _NUMBER_UNITS[tokens[i]]
                i += 1
            replace_span(begin, i, _canonical_number(raw, unit))
            continue

        parsed = _parse_number_words(tokens, i)
        if parsed is not None:
            end, number = parsed
            unit = ""
            if end < len(tokens) and tokens[end] in _NUMBER_UNITS:
                unit = _NUMBER_UNITS[tokens[end]]
                end += 1
            replace_span(i, end, _canonical_number(number, unit))
            i = end
            continue
        i += 1
    output.append(value[cursor:])
    return "".join(output)


def normalize_text(value: object, lowercase: bool = True, remove_punctuation: bool = True,
                   normalize_numbers: bool = True, normalize_glyphs: bool = True,
                   language: str = None, chinese_script: str = "none") -> str:
    """Normalize a transcript before computing an error rate."""
    if not isinstance(value, str):
        raise TypeError("text must be a string")
    if not isinstance(normalize_glyphs, bool):
        raise ValueError("normalize_glyphs must be a boolean")
    language = validate_glyph_options(language, chinese_script)
    if not normalize_glyphs and chinese_script != "none":
        raise ValueError("chinese_script conversion requires normalize_glyphs=True")
    if normalize_glyphs:
        # Keep ideographic sentence stops until numeric spans are identified:
        # mapping "1。2" to "1.2" first would invent a decimal number.
        value = normalize_glyph_text(value, language, chinese_script, normalize_punctuation=False)
    text = " ".join(value.strip().split())
    if lowercase:
        text = text.lower()
    if normalize_numbers:
        if language == 'zh':
            text = re.sub(r'(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff0-9])|(?<=[0-9])\s+(?=[\u3400-\u9fff])', '', text)
        text = normalize_number_expressions(text)
    if remove_punctuation:
        text = _remove_punctuation(text, preserve_numbers=normalize_numbers)
    elif normalize_glyphs:
        text = normalize_glyph_text(text)
    return " ".join(text.split())


def whitespace_tokens(text: str) -> List[str]:
    return text.split() if text else []


def character_tokens(text: str) -> List[str]:
    return [char for char in text if not char.isspace()]


def jieba_tokens(text: str) -> List[str]:
    try:
        import jieba
    except ImportError as exc:
        raise ImportError("tokenizer='jieba' requires the jieba package") from exc
    return [token for token in jieba.cut("".join(text.split()), cut_all=False, HMM=False) if token.strip()]


def error_rate(
    reference: object,
    prediction: object,
    tokenizer: str,
    lowercase: bool = True,
    remove_punctuation: bool = True,
    normalize_numbers: bool = True,
    normalize_glyphs: bool = True,
    language: str = None,
    chinese_script: str = "none",
) -> Optional[float]:
    """Compute WER/CER-style normalized edit distance for one pair of texts."""
    if reference is None or prediction is None:
        return None
    normalize_numbers = normalize_numbers and language != "fr"
    reference_text = normalize_text(reference, lowercase, remove_punctuation, normalize_numbers,
                                    normalize_glyphs, language, chinese_script)
    prediction_text = normalize_text(prediction, lowercase, remove_punctuation, normalize_numbers,
                                     normalize_glyphs, language, chinese_script)
    if not reference_text and not prediction_text:
        return 0.0
    if tokenizer == "whitespace":
        reference_tokens = whitespace_tokens(reference_text)
        prediction_tokens = whitespace_tokens(prediction_text)
    elif tokenizer == "character":
        reference_tokens = character_tokens(reference_text)
        prediction_tokens = character_tokens(prediction_text)
    elif tokenizer == "jieba":
        reference_tokens = jieba_tokens(reference_text)
        prediction_tokens = jieba_tokens(prediction_text)
    else:
        raise ValueError("tokenizer must be 'whitespace', 'character', or 'jieba'")
    from dataflow.utils.speech.metrics import token_counts
    return token_counts(reference_tokens, prediction_tokens)["rate"]
