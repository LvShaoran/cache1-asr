# Hyperparameters: window_seconds=20.0, hop_seconds=10.0,
# output_dir="./audio_windows". Requires 0 < hop_seconds <= window_seconds.
# Input: whole-recording PCM WAV (normally AudioFormatNormalizer output).
# Preserve sample rate, channel count and PCM width; retain silence/non-speech.
# Keep the last short window without padding; stop when a window reaches EOF.
# Times describe actual sample boundaries relative to the input recording.

import hashlib
import json
import math
import wave
from pathlib import Path
from uuid import uuid4

from dataflow import get_logger


class AudioWindowSplitter:
    """Expand whole recordings into overlapping windows with source metadata.

    File paths are unique per run; source/window IDs are deterministic. A supplied
    business ID must identify one recording consistently. Without one, the source
    ID is the SHA-256 of the input file bytes (not of its decoded waveform).
    """

    def __init__(
        self,
        output_dir: str = "./audio_windows",
        window_seconds: float = 20.0,
        hop_seconds: float = 10.0,
        context_seconds: float = None,
    ):
        if isinstance(window_seconds, bool) or isinstance(hop_seconds, bool):
            raise ValueError("Window and hop durations must be positive finite numbers")
        try:
            window_seconds, hop_seconds = float(window_seconds), float(hop_seconds)
        except (TypeError, ValueError):
            raise ValueError("Window and hop durations must be positive finite numbers") from None
        if not (math.isfinite(window_seconds) and math.isfinite(hop_seconds)
                and 0 < hop_seconds <= window_seconds):
            raise ValueError("Require finite durations with 0 < hop_seconds <= window_seconds")
        self.logger = get_logger()
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.window_seconds = window_seconds
        self.hop_seconds = hop_seconds
        if context_seconds is not None and (isinstance(context_seconds, bool) or not isinstance(context_seconds, (int,float)) or not math.isfinite(context_seconds) or context_seconds < 0 or hop_seconds != window_seconds):
            raise ValueError("Context windows require nonnegative context and hop == window")
        self.context_seconds = context_seconds
        self.logger.info(f"Initializing {self.__class__.__name__}...")


    @staticmethod
    def _source_id(source, business_id):
        import pandas as pd

        if business_id is not None:
            if not pd.api.types.is_scalar(business_id):
                raise ValueError("Business source ID must be a string or integer")
            if not pd.isna(business_id):
                if isinstance(business_id, str):
                    if business_id.strip():
                        return business_id
                elif pd.api.types.is_integer(business_id) and not isinstance(business_id, bool):
                    return int(business_id)
                else:
                    raise ValueError("Business source ID must be a string or integer")
        source.seek(0)
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
        source.seek(0)
        return "sha256:" + digest.hexdigest()

    def process(
        self,
        dataframe,
        input_key: str = "normalized_audio_path",
        output_key: str = "window_audio_path",
        source_id_key: str = None,
        source_audio_id_key: str = "source_audio_id",
        window_id_key: str = "window_id",
        start_key: str = "window_start_seconds",
        end_key: str = "window_end_seconds",
    ):
        if self.context_seconds is not None:
            return self._context_windows(dataframe, input_key, output_key)
        self.input_key, self.output_key = input_key, output_key
        self.logger.info("Running AudioWindowSplitter...")
        outputs = [output_key, source_audio_id_key, window_id_key, start_key, end_key]
        keys = [input_key, *outputs] + ([source_id_key] if source_id_key is not None else [])
        if any(not isinstance(key, str) or not key.strip() for key in keys):
            raise ValueError("Column names must be nonempty strings")
        if len(set(outputs)) != len(outputs) or input_key in outputs:
            raise ValueError("Output column names must be distinct and must not replace the audio input")
        if source_id_key in outputs and source_id_key != source_audio_id_key:
            raise ValueError("Only the source ID output may reuse the business ID input column")
        dataframe = dataframe.copy()
        for key in [input_key] + ([source_id_key] if source_id_key is not None else []):
            if key not in dataframe.columns:
                if not dataframe.empty:
                    raise KeyError(key)
                dataframe[key] = []
        for key in outputs:
            if key in dataframe.columns and not (key == source_id_key == source_audio_id_key):
                raise ValueError(f"Output column already exists: {key}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        positions, records = [], []
        for position in range(len(dataframe)):
            created, row_records = [], []
            try:
                value = dataframe[input_key].iloc[position]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("Expected a nonempty local PCM WAV path")
                path = Path(value).expanduser().resolve()
                business_id = dataframe[source_id_key].iloc[position] if source_id_key else None
                with path.open("rb") as source:
                    source_id = self._source_id(source, business_id)
                    with wave.open(source, "rb") as wav:
                        rate, frames = wav.getframerate(), wav.getnframes()
                        channels, width = wav.getnchannels(), wav.getsampwidth()
                        if frames <= 0 or wav.getcomptype() != "NONE":
                            raise ValueError("Expected nonempty uncompressed PCM WAV")
                        window, hop = round(self.window_seconds * rate), round(self.hop_seconds * rate)
                        if not 0 < hop <= window:
                            raise ValueError("Window/hop must each span at least one sample")
                        for start in range(0, frames, hop):
                            end = min(start + window, frames)
                            wav.setpos(start)
                            pcm = wav.readframes(end - start)
                            if len(pcm) != (end - start) * channels * width:
                                raise ValueError("Truncated WAV data")
                            identity = json.dumps([source_id, rate, start, end], ensure_ascii=False).encode("utf-8")
                            window_id = "sha256:" + hashlib.sha256(identity).hexdigest()
                            destination = self.output_dir / f"{uuid4().hex}.wav"
                            with destination.open("xb") as target:
                                created.append(destination)
                                with wave.open(target, "wb") as output:
                                    output.setnchannels(channels)
                                    output.setsampwidth(width)
                                    output.setframerate(rate)
                                    output.writeframes(pcm)
                            row_records.append([str(destination), source_id, window_id, start / rate, end / rate])
                            if end == frames:
                                break
                positions.extend([position] * len(row_records))
                records.extend(row_records)
            except (OSError, ValueError, RuntimeError, EOFError, wave.Error, OverflowError) as exc:
                for destination in created:
                    destination.unlink(missing_ok=True)
                self.logger.warning(f"Skipping row {position}: {exc}")
        dataframe = dataframe.iloc[positions].copy().reset_index(drop=True)
        for index, key in enumerate(outputs):
            dataframe[key] = [record[index] for record in records]
        return dataframe

    def _context_windows(self, dataframe, input_key, output_key):
        import pandas as pd
        from dataflow.utils.speech.vad import VoiceActivityDetector
        from dataflow.utils.speech.stage_support import write_clip
        from dataflow.utils.speech.benchmark import file_hash
        rows = []
        for row in dataframe.to_dict('records'):
            sr, pcm = VoiceActivityDetector.read_wav(row[input_key])
            frames, source_hash = len(pcm)//2, file_hash(row[input_key])
            core, pad = round(self.window_seconds*sr), round(self.context_seconds*sr)
            if core <= 0:
                raise ValueError('Window must contain samples')
            for a in range(0, frames, core):
                b = min(frames,a+core)
                lo,hi = max(0,a-pad),min(frames,b+pad)
                rows.append(dict(row, **{output_key:write_clip(pcm,source_hash,lo,hi,self.output_dir)},
                    core_start_sample=a, core_end_sample=b, input_start_sample=lo, input_end_sample=hi))
        return pd.DataFrame(rows, columns=list(dict.fromkeys([*dataframe.columns,
            output_key,'core_start_sample','core_end_sample','input_start_sample','input_end_sample'])))
