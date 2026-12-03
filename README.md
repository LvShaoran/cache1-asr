# cache1-asr

Code snapshot for the speech pipeline and ASR analysis project.

- `DataFlow/`: DataFlow source, operators, serving clients, prompts, utilities and five speech pipelines.
- `DataFlow/test/core_speech/README.md`: pipeline inputs, configuration and benchmark conversion instructions.
- `scripts/`: data acquisition, evaluation and research utilities. Some utilities reproduce historical experiments and require their original manifests and environment.

This repository contains code, not dataset archives, credentials, model weights or generated experiment outputs. KeSpeech and ChildMandarin recordings, transcripts and derived result data are excluded. Source adapters may still mention these dataset names.

The five published speech pipelines retain their committed portable defaults. Configure local input/output paths and API credentials before running. The latest machine-specific manual-run settings are preserved separately in the local migration record.

Upstream DataFlow licensing and attribution are retained under `DataFlow/`. See the original files for their applicable license.
