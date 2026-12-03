"""Normalize each file to 16 kHz mono PCM16 with explicit channel routing.

One row represents one file/track. Selected channels expand into separate rows;
caller-supplied session/track columns are preserved. This operator does not infer
speakers, align tracks, crop speech, or assign references to expanded outputs.
"""

import hashlib
import json
from numbers import Integral
import shutil
import subprocess
import wave
from pathlib import Path
from uuid import uuid4

from dataflow import get_logger


class AudioNormalizer:
    VERSION = "audio-normalization-v2"

    def __init__(self, output_dir: str = "./normalized_audio", *,
                 channel_mode: str = "select", channel_indices=None,
                 on_error: str = "skip"):
        self.logger = get_logger()
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.sample_rate = 16000
        self.channels = 1
        self.channel_mode, self.channel_indices = self._policy(channel_mode, channel_indices)
        if not isinstance(on_error, str) or on_error not in {"skip", "raise"}:
            raise ValueError("on_error must be 'skip' or 'raise'")
        self.on_error = on_error
        self.logger.info(f"Initializing {self.__class__.__name__}...")

    @staticmethod
    def _policy(mode, indices):
        if not isinstance(mode, str) or mode not in {"select", "all", "mix"}:
            raise ValueError("channel_mode must be 'select', 'all', or 'mix'")
        if mode != "select":
            if indices is not None:
                raise ValueError("channel_indices is only valid for 'select'; 'all'/'mix' use all channels")
            return mode, None
        if indices is None:
            indices = (0,)
        if not isinstance(indices, (list, tuple)) or not indices:
            raise ValueError("channel_indices must be a nonempty list/tuple of zero-based channel indices")
        if any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in indices):
            raise ValueError("channel_indices must contain nonnegative integers")
        indices = tuple(int(i) for i in indices)
        if len(set(indices)) != len(indices):
            raise ValueError("channel_indices must not contain duplicates")
        return mode, indices

    @property
    def config(self):
        """Serializable policy for callers' frozen manifests and cache keys."""
        return dict(version=self.VERSION, sample_rate=self.sample_rate, channels=self.channels,
                    codec="pcm_s16le", channel_mode=self.channel_mode,
                    channel_indices=list(self.channel_indices) if self.channel_indices is not None else None,
                    mix_rule="ffmpeg_ac1", audio_stream_index=0)


    def _row_policy(self, value):
        import pandas as pd

        if value is None or (pd.api.types.is_scalar(value) and pd.isna(value)):
            return self.channel_mode, self.channel_indices
        if not isinstance(value, dict) or not set(value) <= {"mode", "indices"}:
            raise ValueError("Channel config must contain only 'mode' and/or 'indices'")
        mode = value.get("mode", self.channel_mode)
        default_indices = self.channel_indices if mode == self.channel_mode else None
        return self._policy(mode, value.get("indices", default_indices))

    @staticmethod
    def _hash(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _probe(ffprobe, path):
        result = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=sample_rate,channels", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.strip())
        try:
            streams = json.loads(result.stdout)["streams"]
            if len(streams) != 1:
                raise ValueError("Expected an audio stream")
            rate, channels = int(streams[0]["sample_rate"]), int(streams[0]["channels"])
            if min(rate, channels) <= 0:
                raise ValueError("Invalid source sample rate or channel count")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Unable to determine source sample rate and channel count") from exc
        return rate, channels

    def _convert(self, ffmpeg, path, destination, channel_index):
        # destination was exclusively reserved by this call; never overwrite an existing user's file.
        command = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                   "-i", str(path), "-map", "0:a:0", "-vn"]
        if channel_index is not None:
            # Index-based pan avoids layout-dependent mix weights when selecting a channel.
            command += ["-af", f"pan=mono|c0=c{channel_index}"]
        command += ["-ac", "1", "-ar", str(self.sample_rate), "-c:a", "pcm_s16le", str(destination)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=600)
        if result.returncode:
            raise RuntimeError(result.stderr.strip())
        with wave.open(str(destination), "rb") as audio:
            frames = audio.getnframes()
            if (frames <= 0 or audio.getnchannels() != 1 or audio.getframerate() != self.sample_rate
                    or audio.getsampwidth() != 2 or audio.getcomptype() != "NONE"):
                raise ValueError("Expected nonempty 16 kHz mono PCM16 output")
        return frames

    def process(self, dataframe, input_key: str = "audio_path",
            output_key: str = "normalized_audio_path", *, metadata_key: str = "normalization",
            channel_config_key: str = None):
        self.input_key, self.output_key = input_key, output_key
        inputs = [input_key] + ([channel_config_key] if channel_config_key is not None else [])
        outputs = [output_key, metadata_key]
        if any(not isinstance(k, str) or not k.strip() for k in inputs + outputs):
            raise ValueError("Column names must be nonempty strings")
        if len(set(inputs + outputs)) != len(inputs + outputs):
            raise ValueError("Input, config and output column names must be distinct")
        dataframe = dataframe.copy()
        for key in inputs:
            if key not in dataframe.columns:
                if not dataframe.empty:
                    raise KeyError(key)
                dataframe[key] = []
        for key in outputs:
            if key in dataframe.columns:
                raise ValueError(f"Output column already exists: {key}")
        ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
        if ffmpeg is None or ffprobe is None:
            raise FileNotFoundError("FFmpeg and ffprobe are required on PATH in the dataflow environment")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        positions, paths, metadata, created = [], [], [], []
        try:
            for position in range(len(dataframe)):
                row_created, row_metadata = [], []
                try:
                    source = dataframe[input_key].iloc[position]
                    if not isinstance(source, str) or not source.strip():
                        raise ValueError("Expected one nonempty local audio path per row/track")
                    path = Path(source).expanduser().resolve()
                    if not path.is_file():
                        raise FileNotFoundError(str(path))
                    if path.suffix.lower() not in {".wav", ".flac", ".mp3"}:
                        raise ValueError("Supported formats: WAV, FLAC, MP3")
                    mode, indices = self._row_policy(
                        dataframe[channel_config_key].iloc[position] if channel_config_key else None)
                    source_rate, source_channels = self._probe(ffprobe, path)
                    if mode == "select" and max(indices) >= source_channels:
                        raise ValueError(f"Requested channel {max(indices)} but source has {source_channels} channels")
                    chosen = list(indices) if mode == "select" else list(range(source_channels))
                    jobs = [chosen] if mode == "mix" else [[i] for i in chosen]
                    source_hash = self._hash(path)
                    for channels in jobs:
                        index = None if mode == "mix" else channels[0]
                        operation = ("mono" if source_channels == 1 else
                                     "ffmpeg_downmix" if mode == "mix" else "select_channel")
                        destination = self.output_dir / f"{uuid4().hex}.wav"
                        with destination.open("xb"):
                            pass
                        row_created.append(destination)
                        # Selecting the sole channel is the identity operation.
                        # Keep the original -ac 1 conversion for mono inputs.
                        frames = self._convert(ffmpeg, path, destination,
                                               index if source_channels > 1 else None)
                        identity = dict(version=self.VERSION, source_sha256=source_hash, audio_stream_index=0,
                                        channel_operation=operation, channel_indices=channels,
                                        sample_rate=self.sample_rate, codec="pcm_s16le")
                        row_metadata.append(dict(
                            schema_version=self.VERSION,
                            normalized_audio_id=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
                            source_path=str(path), source_sha256=source_hash, source_sample_rate=source_rate,
                            source_channels=source_channels, audio_stream_index=0,
                            channel_mode=mode, channel_operation=operation,
                            channel_index=index, channel_indices=channels,
                            mix_rule="ffmpeg_ac1" if operation == "ffmpeg_downmix" else None,
                            normalized_sample_rate=self.sample_rate, normalized_channels=1,
                            normalized_frames=frames, normalized_wav_sha256=self._hash(destination),
                            time_base=dict(samples="normalized_audio", seconds="input_audio", interval="half_open"),
                            operation_order=["select_channel_or_downmix", "normalize_16k_pcm16"],
                        ))
                except BaseException as exc:
                    # A row expands atomically: do not leave a partial set of its channels.
                    for destination in row_created:
                        destination.unlink(missing_ok=True)
                    recoverable = isinstance(exc, (OSError, ValueError, RuntimeError, EOFError,
                                                  wave.Error, subprocess.SubprocessError))
                    if not recoverable or self.on_error == "raise":
                        raise
                    self.logger.warning(f"Skipping row {position}: {exc}")
                    continue
                created.extend(row_created)
                positions.extend([position] * len(row_created))
                paths.extend(str(p) for p in row_created)
                metadata.extend(row_metadata)
            dataframe = dataframe.iloc[positions].copy().reset_index(drop=True)
            dataframe[output_key] = paths
            dataframe[metadata_key] = metadata
            return dataframe
        except BaseException:
            for destination in created:
                destination.unlink(missing_ok=True)
            raise
