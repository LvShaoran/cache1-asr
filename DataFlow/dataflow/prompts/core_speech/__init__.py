"""Prompt templates used by the speech generation and RAG pipelines."""

from .rag import SpeechRAGAnswerPrompt
from .smoothing import TranscriptSmoothingPrompt

__all__ = ["SpeechRAGAnswerPrompt", "TranscriptSmoothingPrompt"]
