"""Reject incompatible numbered RAG stages before any model call or overwrite."""
import json
from pathlib import Path
from dataflow.utils.speech.stage_support import save


def prepare_rag_run(directory, resume, stages):
    directory = Path(directory)
    marker = directory / 'pipeline_layout.json'
    layout = dict(version=3, stages=stages, asr_retry_on_abnormal=True)
    if directory.exists():
        if not resume:
            raise FileExistsError(str(directory))
        if marker.exists():
            if json.loads(marker.read_text()) != layout:
                raise ValueError('RAG stage layout changed; use a new output directory')
        elif any(directory.iterdir()):
            raise ValueError('Legacy RAG output layout: use a new output directory; existing results were not modified')
    directory.mkdir(parents=True, exist_ok=True)
    save(marker, layout)
