# VoxPopuli speech-to-text evaluation

## Reproduce the report

With Python 3.11 or later, run these commands from the repository root:

```sh
python -m pip install -r requirements.lock.txt
python -m pip install --no-deps -e .
python -m asr_eval.cli score
```

Scoring runs offline using the saved transcripts for all 628 clips. Open the [report with answers to the four exercise questions](analysis/report.md) or the [score summary](analysis/summary.csv).

To rely only on the package constraints in `pyproject.toml`, use `python -m pip install -e .` instead of the lock-file commands. The lock pins direct dependencies for a reproducible installation.

## Optional: collect fresh transcripts

Copy `.env.example` to `.env` and add your Deepgram, ElevenLabs, and Groq API keys. Run the commands below to download the audio, recompute the metadata, call the providers, and score their responses in a separate directory.

```sh
python -m asr_eval.cli --run-dir work/fresh --cache-dir work/fresh-cache prepare
python -m asr_eval.cli --run-dir work/fresh --cache-dir work/fresh-cache transcribe
python -m asr_eval.cli --run-dir work/fresh score
```

The new report is written to `work/fresh/analysis/report.md`.
