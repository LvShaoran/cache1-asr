"""Audio-grounded ASR annotation. Importing this package never loads a model."""
from .schema import AttributionConfig, Sample
from .engine import AttributionEngine

__all__ = ['AttributionConfig', 'Sample', 'AttributionEngine']
