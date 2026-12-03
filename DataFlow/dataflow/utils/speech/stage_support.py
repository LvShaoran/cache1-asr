"""Small data/audio helpers and opt-in, same-run progress for speech operators."""

import json
import wave
from pathlib import Path
import pandas as pd
from dataflow.utils.storage import DummyStorage, FileStorage
from dataflow.utils.speech.benchmark import digest


def memory_storage(rows):
    storage = DummyStorage()
    storage.set_data(pd.DataFrame(rows, dtype=object))
    return storage


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


class SpeechProgress:
    """Persist successful units. Reuse requires the same input/config/output directory.

    This is not a model/config cache. Only explicit resume reads existing files;
    corrupt or mismatched files raise instead of silently becoming valid results.
    A run directory must have a single writer.
    """

    def __init__(self, directory=None, resume=False):
        self.directory = Path(directory) if directory is not None else None
        self.resume = resume

    def run(self, identity, compute, validate):
        if self.directory is None:
            return compute()
        path = self.directory / (digest(identity) + ".json")
        if self.resume and path.exists():
            try:
                entry = json.loads(path.read_text(encoding="utf-8"))
                if entry["identity"] != identity or entry["version"] != 1:
                    raise ValueError("Progress identity/version mismatch")
                value = entry["result"]
                validate(value)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"Invalid speech progress: {path}: {exc}") from exc
            return value
        value = compute()
        validate(value)
        save(path, dict(version=1, identity=identity, result=value))
        return value


def validate_record_result(record, stage):
    """Check required stage fields and the audio files needed by later stages."""
    if not isinstance(record, dict):
        raise ValueError("Expected a speech record")
    if not Path(record["normalized_audio"]["path"]).is_file():
        raise ValueError("Missing normalized audio; restore files before resuming")
    if not isinstance(record["references"], list) or not isinstance(record["scopes"], list):
        raise ValueError("Missing reference/scope lists")
    if stage == "sed":
        sed = record["annotations"]["sed"]
        if sed["status"] != "valid" or not isinstance(sed["items"], list):
            raise ValueError("Incomplete SED stage")
        if not isinstance(sed["windows"], list) or not isinstance(record["routing"], dict):
            raise ValueError("Incomplete SED evidence/routing")
    if stage in {"segment", "asr"}:
        if not isinstance(record["segments"], list):
            raise ValueError("Missing segments")
        for segment in record["segments"]:
            if not Path(segment["audio_path"]).is_file():
                raise ValueError("Missing segment audio; restore files before resuming")
            if stage == "asr":
                for key in ("transcript", "default_transcript"):
                    if not isinstance(segment[key], str):
                        raise ValueError("Incomplete ASR transcript")
                if not isinstance(segment["retry_triggered"], bool):
                    raise ValueError("Incomplete ASR retry status")
                retry = segment["retry_transcript"]
                if (segment["retry_triggered"] and not isinstance(retry, str)
                        or not segment["retry_triggered"] and retry is not None):
                    raise ValueError("Incomplete ASR retry transcript")


def resume_stage(storage, record_key, stage, resume=False):
    """Skip an existing complete FileStorage stage without changing step numbering."""
    if not resume or not isinstance(storage, FileStorage):
        return False
    path = Path(storage._get_cache_file_path(storage.operator_step + 1))
    if not path.exists():
        return False
    if storage.cache_type not in {"json", "jsonl"} or not storage.preserve_json_types:
        raise ValueError("Speech resume requires lossless JSON FileStorage")
    try:
        frame = storage._load_local_file(str(path), storage.cache_type)
        if record_key not in frame:
            raise ValueError(f"Missing {record_key}")
        for record in frame[record_key]:
            validate_record_result(record, stage)
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"Invalid completed speech stage: {path}: {exc}") from exc
    storage.logger.info(f"Resuming: reuse completed {stage} stage {path}")
    return True


def write_clip(pcm, source_hash, start, end, output_dir, rate=16000):
    if not 0 <= start < end <= len(pcm) // 2:
        raise ValueError("Clip outside normalized audio")
    path = Path(output_dir) / (digest([source_hash, start, end, rate]) + ".wav")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(pcm[start * 2 : end * 2])
    return str(path)


def transport_audio(path, output_dir):
    from dataflow.utils.speech.vad import VoiceActivityDetector

    rate, pcm = VoiceActivityDetector.read_wav(path)
    if len(pcm) // 2 >= round(0.1 * rate):
        return path
    from dataflow.utils.speech.benchmark import file_hash

    return write_clip(
        pcm + b"\0" * (round(0.5 * rate) * 2 - len(pcm)),
        file_hash(path),
        0,
        round(0.5 * rate),
        output_dir,
        rate,
    )


def update_records(storage, record_key, transform):
    frame = storage.read("dataframe").copy()
    if record_key not in frame:
        raise KeyError(record_key)
    frame[record_key] = pd.array(
        [transform(r) for r in frame[record_key]], dtype=object
    )
    storage.write(frame)
    return record_key
