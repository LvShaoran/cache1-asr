"""ASR request validation and the frozen abnormal-length retry rule."""
from dataflow.utils.speech.error_rates import normalize_text, character_tokens


def abnormal_transcript(text, seconds, language):
    cleaned = normalize_text(text, normalize_numbers=False, language=language)
    return len(character_tokens(cleaned)) > max(100, 20 * seconds)


def transcribe_batch(serving, paths, system_prompt):
    texts = serving.generate_from_input(user_inputs=paths, system_prompt=system_prompt) if paths else []
    if not isinstance(texts, (list, tuple)) or len(texts) != len(paths):
        raise RuntimeError("ASR response count does not match input count")
    return texts


def transcribe_one(serving, path, system_prompt):
    text = transcribe_batch(serving, [path], system_prompt)[0]
    if not isinstance(text, str):
        raise ValueError("ASR transcript must be a string")
    return text
