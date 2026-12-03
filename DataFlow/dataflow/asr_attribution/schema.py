"""Versioned data contracts; results use the layout in idea1 section 11.2."""
from dataclasses import asdict, dataclass, field
from enum import Enum
import math

SCHEMA_VERSION = '1.0.0'
LABELS = {
    'edit_operation': 'SUBSTITUTION INSERTION DELETION COMPLEX NONE_AFTER_NORMALIZATION',
    'pronunciation_relation': 'IDENTICAL_PRONUNCIATION TONE_ONLY_DIFFERENCE NEAR_PRONUNCIATION DIFFERENT_PRONUNCIATION NOT_APPLICABLE UNKNOWN',
    'semantic_relation': 'EQUIVALENT DIFFERENT REFERENT_UNVERIFIABLE REFERENCE_VARIANT NOT_APPLICABLE UNKNOWN',
    'format_relation': 'DETERMINISTIC_EQUIVALENT ALLOWED_ORTHOGRAPHIC_VARIANT APPLICATION_MISMATCH NONE UNKNOWN',
    'entity_type': 'NONE PERSON LOCATION ORGANIZATION PRODUCT EVENT WORK OTHER_ENTITY MIXED UNKNOWN',
    'quantitative_type': 'NOT_QUANTITATIVE NUMBER MONEY DATE TIME PERCENTAGE MEASUREMENT PHONE_OR_IDENTIFIER MIXED UNKNOWN',
    'linguistic_functions': 'NEGATION MODALITY STATUS_CHANGE TEMPORAL_RELATION QUANTIFIER DISFLUENCY FUNCTION_WORD CONTENT_WORD CODE_SWITCHING ABBREVIATION OTHER',
    'format_type': 'NUMERAL_STYLE PUNCTUATION CAPITALIZATION WHITESPACE FULL_HALF_WIDTH URL EMAIL UNIT_STYLE SCRIPT_VARIANT DISFLUENCY_STYLE OTHER',
    'audio_support': 'REFERENCE_ONLY HYPOTHESIS_ONLY BOTH_COMPATIBLE NEITHER_COMPATIBLE UNCERTAIN NOT_EVALUATED NOT_APPLICABLE',
    'context_support': 'REFERENCE_ONLY HYPOTHESIS_ONLY BOTH_COMPATIBLE NEITHER_COMPATIBLE INSUFFICIENT CONFLICTING NOT_EVALUATED NOT_APPLICABLE',
    'external_support': 'REFERENCE_ONLY HYPOTHESIS_ONLY BOTH_COMPATIBLE NEITHER_COMPATIBLE INSUFFICIENT NOT_AVAILABLE NOT_EVALUATED NOT_APPLICABLE',
    'overall_evidence_status': 'SUFFICIENT MISSING_BUT_OBTAINABLE UNDERDETERMINED CONFLICTING PROCESSING_FAILED UNRESOLVED',
    'evidence_type': 'DETERMINISTIC_RULE TEXT_PAIR LOCAL_TEXT_CONTEXT LONG_TEXT_CONTEXT LOCAL_AUDIO FULL_AUDIO_CONTEXT EXTERNAL_ENTITY_KNOWLEDGE DOMAIN_KNOWLEDGE HUMAN_LINGUISTIC_JUDGMENT',
    'availability': 'AVAILABLE MISSING NOT_REQUESTED NOT_APPLICABLE FAILED',
    'attribution': 'DETERMINISTIC_EQUIVALENCE VALID_VARIANT AUDIO_UNDERDETERMINED CONTEXT_RESOLVED_REFERENCE CONTEXT_RESOLVED_HYPOTHESIS ASR_CONTENT_ERROR REFERENCE_ERROR APPLICATION_FORM_MISMATCH BOTH_REFERENCE_AND_ASR_WRONG UNRESOLVED_CONFLICT PROCESSING_ERROR',
    'content_fidelity': 'SUPPORTED CONTRADICTED UNDERDETERMINED NOT_APPLICABLE UNRESOLVED',
    'application_fidelity': 'PASS FAIL NOT_APPLICABLE UNVERIFIABLE UNRESOLVED',
    'risk_types': 'NONE_IDENTIFIED ENTITY_IDENTITY NUMERIC_VALUE FINANCIAL_AMOUNT DATE_TIME NEGATION_OR_POLARITY MEDICAL_SAFETY LEGAL_COMMITMENT ACTION_ITEM CONTACT_OR_IDENTIFIER DOWNSTREAM_TASK OTHER',
    'severity': 'LOW MEDIUM HIGH CRITICAL UNKNOWN',
}
LABELS = {k: tuple(v.split()) for k, v in LABELS.items()}
AudioSupport = Enum('AudioSupport', {x: x for x in LABELS['audio_support']}, type=str)


@dataclass(frozen=True)
class AttributionConfig:
    language: str = 'zh'
    transcription_policy: str = 'verbatim'
    normalize_width: bool = True
    remove_whitespace: bool = True
    remove_punctuation: bool = True
    lowercase: bool = False
    normalize_numbers: bool = False
    merge_gap_chars: int = 1
    context_chars: int = 24
    audio_padding_sec: float = 0.5
    consistency_check: str = 'off'  # optional reference/common-error audit; explicitly opt in
    audit_sample_rate: float = 0.1
    audit_seed: str = 'audit-v1'
    audio_confidence_threshold: float = 0.8  # provisional model score, NOT calibrated probability
    max_attempts: int = 2
    max_text_chars: int = 12000
    max_audio_seconds: float = 120.0
    word_tokenizer: str = 'auto'

    def __post_init__(self):
        if self.transcription_policy != 'verbatim':
            raise ValueError('v1 implements verbatim transcription only')
        if self.language not in ('zh', 'en') or self.word_tokenizer not in ('auto', 'jieba', 'whitespace'):
            raise ValueError('Unsupported language/tokenizer')
        if self.consistency_check not in ('all', 'sample', 'off'):
            raise ValueError('consistency_check must be all, sample or off')
        for key in ('normalize_width', 'remove_whitespace', 'remove_punctuation', 'lowercase', 'normalize_numbers'):
            if type(getattr(self, key)) is not bool:
                raise ValueError(key + ' must be bool')
        for key in ('merge_gap_chars', 'context_chars', 'max_attempts', 'max_text_chars'):
            value = getattr(self, key)
            if type(value) is not int or value < (0 if key in ('merge_gap_chars', 'context_chars') else 1):
                raise ValueError('Invalid ' + key)
        for key in ('audio_padding_sec', 'audit_sample_rate', 'audio_confidence_threshold', 'max_audio_seconds'):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError('Invalid ' + key)
        if self.max_audio_seconds <= 0 or not 0 <= self.audit_sample_rate <= 1 or not 0 <= self.audio_confidence_threshold <= 1:
            raise ValueError('Invalid range')
        if not isinstance(self.audit_seed, str):
            raise ValueError('audit_seed must be str')

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Sample:
    sample_id: str
    audio_path: str
    reference: str
    hypothesis: str
    metadata: dict = field(default_factory=dict)
    context: dict = field(default_factory=dict)
    alignments: dict = field(default_factory=dict)
    processing_provenance: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def provenance(source, version, evidence_ids=(), confidence=None):
    return dict(source=source, model_or_rule_version=version,
                evidence_ids=list(evidence_ids), confidence=confidence,
                confidence_scope='uncalibrated_model_score' if confidence is not None else 'not_estimated')
