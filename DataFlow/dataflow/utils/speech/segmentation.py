# Hyperparameters: min_speech_duration_ms=250, min_silence_duration_ms=300,
# speech_pad_ms=100, frame_duration_ms=30, rms_threshold=0.01,
# webrtc_aggressiveness=2, silero_threshold=0.5, silence_threshold_db=-35.
# Defaults are stored in the shared detector; only audio paths enter the dataframe.
# RMS/FFmpeg detect energy/silence, not speech semantics.
# Optional packages: silero-vad (silero), webrtcvad (webrtc). FFmpeg needs PATH.

import subprocess
import wave
from pathlib import Path
from uuid import uuid4

from dataflow import get_logger
from dataflow.utils.speech.vad import VoiceActivityDetector


class VADSplitter:
    """Split normalized 16 kHz mono PCM WAV files into speech segments.

    ``silero`` is the default model backend. ``webrtc``, ``rms``, and
    ``ffmpeg`` are lightweight alternatives selected at construction time.
    Optional backend packages are imported only when that backend is used.
    """

    def __init__(self, output_dir: str = "./vad_segments", backend: str = "silero"):
        self.logger = get_logger()
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.backend = backend
        self.detector = VoiceActivityDetector(backend=backend, speech_pad_ms=100)
        self.logger.info(f"Initializing {self.__class__.__name__} with backend={backend}...")


    @staticmethod
    def _write_wav(path: str, sample_rate: int, pcm: bytes):
        with wave.open(path, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm)

    def process(self, dataframe, input_key: str = "normalized_audio_path", output_key: str = "segment_audio_path"):
        self.input_key, self.output_key = input_key, output_key
        self.logger.info("Running VADSplitter...")
        dataframe = dataframe.copy()
        self.logger.info(f"Loading, number of rows: {len(dataframe)}")
        if input_key not in dataframe.columns:
            if not dataframe.empty:
                raise KeyError(input_key)
            # Empty JSONL has no column schema; allow downstream empty batches.
            dataframe[input_key] = []
        if output_key in dataframe.columns:
            raise ValueError(f"Output column already exists: {output_key}")
        self.detector.prepare()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        positions, outputs = [], []
        for position, source in enumerate(dataframe[input_key].tolist()):
            created = []
            try:
                if not isinstance(source, str) or not source.strip():
                    raise ValueError("Expected a nonempty local WAV path")
                path = str(Path(source).expanduser().resolve())
                sample_rate, pcm = self.detector.read_wav(path)
                segments = self.detector.detect(path, pcm, sample_rate)
                if not segments:
                    self.logger.info(f"Skipping row {position}: no speech detected")
                for start, end in segments:
                    destination = self.output_dir / f"{uuid4().hex}.wav"
                    created.append(destination)
                    self._write_wav(str(destination), sample_rate, pcm[start * 2:end * 2])
                positions.extend([position] * len(created))
                outputs.extend(str(path) for path in created)
            except (OSError, ValueError, RuntimeError, EOFError, wave.Error, subprocess.SubprocessError) as exc:
                for path in created:
                    path.unlink(missing_ok=True)
                self.logger.warning(f"Skipping row {position}: {exc}")
        dataframe = dataframe.iloc[positions].copy().reset_index(drop=True)
        dataframe[output_key] = outputs
        return dataframe


def scope_segments(waveform, vad, start, end, rate, mode, routed=False):
    """Preserve/pauses cover the full assigned scope; vad retains speech only."""
    from dataflow.utils.speech.benchmark import pause_cuts
    if mode == "preserve":
        return [(0, end-start, "provided_boundary_after_sed" if routed else "provided_boundary")]
    local = [(max(a, start)-start, min(b, end)-start) for a, b in vad if a < end and b > start]
    if mode == "vad":
        return [(a, b, "vad_speech") for a, b in local]
    if mode == "pauses":
        return pause_cuts(waveform[start:end], local, rate)
    raise ValueError("Expected preserve, pauses or vad segmentation")
