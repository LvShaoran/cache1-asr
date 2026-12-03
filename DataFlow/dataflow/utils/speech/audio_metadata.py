"""Read audio headers without resampling or altering the source."""
from pathlib import Path

def audio_metadata(source):
    import soundfile as sf
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Expected a nonempty local audio path")
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(str(path))
    if path.suffix.lower() not in {".wav", ".flac", ".mp3"}:
        raise ValueError("Supported formats: WAV, FLAC, MP3")
    info = sf.info(str(path))
    if info.samplerate <= 0 or info.channels <= 0 or info.frames < 0:
        raise ValueError("Invalid audio metadata")
    return {
        "duration_seconds": float(info.frames / info.samplerate),
        "sample_rate": int(info.samplerate),
        "frames": int(info.frames),
        "channels": int(info.channels),
        "file_size_bytes": int(path.stat().st_size),
        "format": info.format,
        "subtype": info.subtype,
    }
