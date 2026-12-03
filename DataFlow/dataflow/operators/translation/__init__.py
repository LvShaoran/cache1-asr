"""Text translation and reference-based evaluation, independent of ASR."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .eval.translation_quality_evaluator import TranslationQualityEvaluator
else:
    import sys

    from dataflow.utils.registry import (
        LazyLoader,
        generate_import_structure_from_type_checking,
    )

    _path = "dataflow/operators/translation/"
    sys.modules[__name__] = LazyLoader(
        __name__, _path, generate_import_structure_from_type_checking(__file__, _path))
