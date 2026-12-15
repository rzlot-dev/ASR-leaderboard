"""Command-line entry point for preparation, inference and offline scoring."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from dotenv import load_dotenv
from filelock import FileLock, Timeout

from .analysis import evaluate, reference_facts
from .collection import PROVIDERS, collect, prepare
from .storage import read_json


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("results/voxpopuli"))
    parser.add_argument("--cache-dir", type=Path, default=Path("work"))
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare", help="Download pinned audio and freeze a manifest")
    setup.add_argument("--size", type=positive, help="Sample this many clips (default: all 628)")
    transcribe = commands.add_parser("transcribe", help="Collect and cache provider responses")
    transcribe.add_argument("--provider", nargs="+", choices=list(PROVIDERS), default=list(PROVIDERS))
    transcribe.add_argument("--limit", type=positive, help="Process N clips in fixed shuffled order")
    commands.add_parser("score", help="Generate a report and audit files from cached predictions")
    args = parser.parse_args(argv)
    run, cache = args.run_dir, args.cache_dir
    run.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(run / ".run.lock"), timeout=0):
            if args.command == "prepare":
                manifest = prepare(run, cache, args.size)
                clips = manifest["clips"]
                reference_facts(run / "reference_facts.csv", clips)
                minutes = sum(clip["seconds"] for clip in clips) / 60
                print(f"Prepared {len(clips)} clips, {minutes:.1f} minutes.")
                return 0
            manifest = read_json(run / "manifest.json")
            if args.command == "score":
                analysis_dir = Path("analysis") if run == Path("results/voxpopuli") else run / "analysis"
                evaluate(run, manifest, analysis_dir)
                return 0
            load_dotenv(Path.cwd() / ".env", interpolate=False)
            status = 0
            providers = list(dict.fromkeys(args.provider))
            with ThreadPoolExecutor(max_workers=len(providers)) as pool:
                pending = {pool.submit(collect, run, cache, manifest, name, args.limit): name
                           for name in providers}
                for future in as_completed(pending):
                    provider = pending[future]
                    try:
                        future.result()
                    except (ValueError, RuntimeError, KeyError, IndexError, requests.RequestException, OSError) as exc:
                        print(f"{provider}: {exc}", file=sys.stderr, flush=True)
                        status = 1
            return status
    except Timeout:
        print("Another process is using this run or cache entry.", file=sys.stderr)
    except (ValueError, KeyError, OSError, requests.RequestException) as exc:
        print(str(exc), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
