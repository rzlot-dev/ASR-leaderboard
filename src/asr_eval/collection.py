"""Prepare VoxPopuli audio and collect resumable transcription results."""

import hashlib
import io
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests
import soundfile as sf
import webrtcvad
from filelock import FileLock
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .storage import atomic_write, read_json, write_json

DATASET = "ArtificialAnalysis/VoxPopuli-Cleaned-AA"
REVISION = "07adf4a242e2e5dd955a230909c177573c978ee3"
BASE = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}"
EXPECTED_CLIPS = 628
SEED = 2026

PROVIDERS = {
    "deepgram": {
        "endpoint": "https://api.deepgram.com/v1/listen",
        "options": {"model": "nova-3", "language": "en", "smart_format": "false"},
    },
    "elevenlabs": {
        "endpoint": "https://api.elevenlabs.io/v1/speech-to-text",
        "options": {"model_id": "scribe_v2", "language_code": "eng", "tag_audio_events": "false"},
    },
    "groq": {
        "endpoint": "https://api.groq.com/openai/v1/audio/transcriptions",
        "options": {
            "model": "whisper-large-v3-turbo", "language": "en", "response_format": "json",
            "temperature": "0",
            "prompt": "Transcribe the audio verbatim, outputting only spoken words in sequence.",
        },
    },
}


def fetch(url):
    retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        response = session.get(url, timeout=(10, 90))
        response.raise_for_status()
        return response.content


def sample(rows, limit):
    ordered = sorted(rows, key=lambda row: (row["duration"], row["id"]))
    if limit is None or limit == len(rows):
        return ordered
    if not 1 <= limit <= len(rows):
        raise ValueError(f"Choose a sample size between 1 and {len(rows)}.")
    rng = random.Random(SEED)
    # One random item per equally populated duration band.
    return [
        rng.choice(ordered[i * len(rows) // limit : (i + 1) * len(rows) // limit])
        for i in range(limit)
    ]


def non_speech_fraction(pcm, rate, mode):
    """Run one stateful detector per clip. Weight the padded last frame by real time."""
    detector = webrtcvad.Vad(mode)
    non_speech_bytes = 0
    frame_bytes = 2 * (rate // 50)  # 20 ms of mono PCM16
    for start in range(0, len(pcm), frame_bytes):
        frame = pcm[start:start + frame_bytes]
        if not detector.is_speech(frame.ljust(frame_bytes, b"\0"), rate):
            non_speech_bytes += len(frame)
    return non_speech_bytes / len(pcm)


def load_audio(row, cache):
    filename = row["file_name"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+\.wav", filename) or row["url"] != f"audio/{filename}":
        raise ValueError("Unexpected audio path in the upstream manifest.")
    path = cache / REVISION / "audio" / filename
    data = path.read_bytes() if path.exists() else fetch(f"{BASE}/{row['url']}")
    with sf.SoundFile(io.BytesIO(data)) as audio:
        frames = audio.frames
        rate = audio.samplerate
        duration = frames / rate
        samples = audio.read(dtype="float32")
        if not frames or len(samples) != frames:
            raise ValueError(f"Incomplete WAV file {filename}")
        if audio.channels != 1 or rate not in (8000, 16000, 32000, 48000):
            raise ValueError(f"Unsupported VAD audio format for {filename}")
        pcm = (samples * 32768).round().clip(-32768, 32767).astype("int16").tobytes()
    if not path.exists():
        atomic_write(path, data)
    return {
        "id": row["id"],
        "recording": row["id"].rsplit("_", 1)[0],
        "file": filename,
        "reference": row["transcript"],
        "published_duration": float(row["duration"]),
        "seconds": duration,
        "non_speech_mode1": non_speech_fraction(pcm, rate, 1),
        "non_speech_mode2": non_speech_fraction(pcm, rate, 2),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def prepare(run: Path, cache: Path, limit=None):
    source = cache / REVISION / "source.jsonl"
    if not source.exists():
        atomic_write(source, fetch(f"{BASE}/voxpopuli_cleaned_aa_v1.jsonl"))
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines() if line]
    if len(rows) != EXPECTED_CLIPS or len({r["id"] for r in rows}) != EXPECTED_CLIPS:
        raise ValueError("Unexpected clip count or duplicate IDs in the pinned split.")
    selection = sample(rows, limit)
    path = run / "manifest.json"
    if path.exists():
        old = read_json(path)
        if old["revision"] != REVISION or [c["id"] for c in old["clips"]] != [r["id"] for r in selection]:
            raise ValueError("This run already has another selection. Choose a new --run-dir.")
    with ThreadPoolExecutor(max_workers=6) as pool:
        clips = list(pool.map(lambda row: load_audio(row, cache), selection))
    manifest = {
        "dataset": DATASET, "revision": REVISION, "population": len(rows),
        "sampling": "full" if len(selection) == len(rows) else "duration-stratified",
        "seed": SEED, "clips": clips,
    }
    write_json(path, manifest)
    return manifest


class ProviderHTTPError(RuntimeError):
    def __init__(self, name, status):
        super().__init__(f"{name} returned HTTP {status}. Check the request, access, or quota.")
        self.status = status


def request_transcript(session, name, key, audio):
    endpoint = PROVIDERS[name]["endpoint"]
    options = PROVIDERS[name]["options"]
    if name == "deepgram":
        args = dict(headers={"Authorization": f"Token {key}", "Content-Type": "audio/wav"},
                    params=options, data=audio)
    else:
        auth = {"xi-api-key": key} if name == "elevenlabs" else {"Authorization": f"Bearer {key}"}
        args = dict(headers=auth, data=options, files={"file": ("clip.wav", audio, "audio/wav")})
    for attempt in range(4):
        response = session.post(endpoint, **args, timeout=(10, 90), allow_redirects=False)
        if response.status_code not in {429, 502, 503, 504} or attempt == 3:
            break
        wait = response.headers.get("Retry-After", "")
        delay = float(wait) if wait.replace(".", "", 1).isdigit() else 3 * 2**attempt
        if delay > 120:
            break
        time.sleep(delay)
    if response.status_code != 200:
        raise ProviderHTTPError(name, response.status_code)
    body = response.json()
    if name == "deepgram":
        text = body["results"]["channels"][0]["alternatives"][0]["transcript"]
    else:
        text = body["text"]
    if not isinstance(text, str):
        raise ValueError(f"{name} returned an invalid transcript.")
    return text, body


def collect(run, cache, manifest, name, limit=None):
    config = {"provider": name, **PROVIDERS[name]}
    path = run / "predictions" / f"{name}.json"
    failure_path = run / "failures" / f"{name}.json"
    failures = read_json(failure_path) if failure_path.exists() else {}
    output = read_json(path) if path.exists() else {"config": config, "clips": {}}
    if output["config"] != config:
        raise ValueError(f"{name} request settings changed. Use a new run directory.")
    transcripts = output["clips"]
    if failures.keys() & transcripts.keys():
        failures = {clip_id: failure for clip_id, failure in failures.items() if clip_id not in transcripts}
        write_json(failure_path, failures)
    config_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    raw_dir = cache / "responses" / name / config_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    selected = manifest["clips"].copy()
    random.Random(manifest["seed"]).shuffle(selected)
    selected = selected[:limit]
    key_name = f"{name.upper()}_API_KEY"
    requested, last_call, consecutive_failures = 0, 0.0, 0
    with requests.Session() as session:
        for clip in selected:
            clip_id, digest = clip["id"], clip["sha256"]
            existing = transcripts.get(clip_id)
            if existing is not None:
                if existing["sha256"] != digest:
                    raise ValueError(f"Audio changed for {clip_id}. Use a new run directory.")
                continue
            raw_path = raw_dir / f"{digest}.json"
            with FileLock(str(raw_path) + ".lock", timeout=600):
                if raw_path.exists():
                    record = read_json(raw_path)
                else:
                    key = os.environ.get(key_name)
                    if not key:
                        raise ValueError(f"Set {key_name} in the project .env.")
                    audio = (cache / manifest["revision"] / "audio" / clip["file"]).read_bytes()
                    if hashlib.sha256(audio).hexdigest() != digest:
                        raise ValueError(f"Audio checksum mismatch for {clip_id}.")
                    if name == "groq":
                        time.sleep(max(0, 3.1 - (time.monotonic() - last_call)))
                    last_call = time.monotonic()
                    try:
                        text, body = request_transcript(session, name, key, audio)
                    except (ProviderHTTPError, requests.RequestException) as exc:
                        status = exc.status if isinstance(exc, ProviderHTTPError) else None
                        failures[clip_id] = {"status": status, "error_type": type(exc).__name__,
                                             "time": datetime.now(timezone.utc).isoformat()}
                        write_json(failure_path, failures)
                        consecutive_failures += 1
                        if status in {400, 413, 415, 422} and consecutive_failures < 3:
                            continue
                        raise
                    requested += 1
                    record = {"text": text, "collected_at": datetime.now(timezone.utc).isoformat(),
                              "sha256": digest, "response": body}
                    write_json(raw_path, record)
            transcripts[clip_id] = {k: record[k] for k in ("text", "sha256", "collected_at")}
            write_json(path, output)
            consecutive_failures = 0
            if failures.pop(clip_id, None) is not None:
                write_json(failure_path, failures)
            if len(transcripts) % 50 == 0:
                print(f"{name}: {len(transcripts)} saved", flush=True)
    print(f"{name}: {len(transcripts)} saved, {requested} newly transcribed.")
    if any(c["id"] not in transcripts for c in selected):
        raise RuntimeError(f"Some {name} clips failed. See {failure_path} and rerun to retry.")
