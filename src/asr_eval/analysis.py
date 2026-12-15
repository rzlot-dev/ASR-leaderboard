"""Score transcripts, check numeric facts and audit speech-density metadata."""

import csv
import itertools
import math
import random
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean, median

import jiwer
from whisper_normalizer.english import EnglishTextNormalizer

from .collection import SEED
from .storage import read_json, write_csv

# Published VoxPopuli WER (%) from AA-WER v2.2.
PUBLISHED = {"deepgram": 2.95, "elevenlabs": 1.74, "groq": 3.97}

WHISPER = EnglishTextNormalizer()
# For the unit check, keep the two spellings separate without moving any fact offsets.
WHISPER_WITH_TONNES = EnglishTextNormalizer()
for unit in ("tonne", "tonnes"):
    del WHISPER_WITH_TONNES.standardize_spellings.mapping[unit]
WORDS = re.compile(r"[£€$]?[+-]?\d+(?:[.,]\d+)*%?|[^\W_]+(?:'[^\W_]+)*|[%£€$]")
UNITS = {
    "year", "years", "day", "days", "month", "months", "hour", "hours", "minute", "minutes",
    "kilometer", "kilometers", "kilometre", "kilometres", "ton", "tons", "tonne", "tonnes",
    "percent", "euros", "euro", "dollars", "dollar", "pounds", "pound",
}


@lru_cache(maxsize=8192)
def surface(text):
    """Keep written forms, fillers, and numeric punctuation for the alternate WER."""
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'").replace("−", "-")
    return " ".join(WORDS.findall(text))


@lru_cache(maxsize=8192)
def benchmark(text, distinguish_tonnes=False):
    """Approximate the documented AA policy from a pinned Whisper normalizer."""
    text = re.sub(r"\b(\d{1,2}):00\s*([ap])\.?m\.?\b", r"\1\2m", text, flags=re.I)
    text = re.sub(r"\btotalled\b", "totaled", text, flags=re.I)
    normalizer = WHISPER_WITH_TONNES if distinguish_tonnes else WHISPER
    return " ".join(normalizer(text).split())


def errors(ref, hyp):
    if not ref:
        raise ValueError("WER needs a nonempty normalized reference.")
    result = jiwer.process_words(ref, hyp)
    return result.substitutions, result.insertions, result.deletions, len(ref.split())


def fact_tokens(text, distinguish_tonnes=False):
    # In the fact metric, represent symbols and their spoken units identically.
    text = benchmark(text, distinguish_tonnes).replace("%", " percent ")
    for symbol, unit in (("$", "dollars"), ("£", "pounds"), ("€", "euros")):
        text = re.sub(re.escape(symbol) + r"\s*([+-]?\d+(?:\.\d+)?)", r"\1 " + unit, text)
    return [{"one": "1", "zero": "0"}.get(w, w) for w in text.split()]


def fact_spans(tokens):
    """Eligible facts are years (1900–2099) and numbers followed by a supported unit."""
    for i, word in enumerate(tokens):
        if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", word):
            continue
        if i + 1 < len(tokens) and tokens[i + 1] in UNITS:
            yield i, i + 2
        elif re.fullmatch(r"(19|20)\d\d", word):
            yield i, i + 1


def reference_facts(path, clips):
    """Seed a reference-only worksheet and load reviewed spans on every rerun."""
    tokens = {c["id"]: fact_tokens(c["reference"]) for c in clips}
    if not path.exists():
        rows = [
            {"id": clip_id, "start": a, "end": b, "fact": " ".join(words[a:b]),
             "include": 1, "reference_tokens": " ".join(words)}
            for clip_id, words in tokens.items() for a, b in fact_spans(words)
        ]
        write_csv(path, ["id", "start", "end", "fact", "include", "reference_tokens"], rows)
    spans = {clip_id: [] for clip_id in tokens}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            clip_id = row["id"]
            if row["include"] == "0":
                continue
            a, b = int(row["start"]), int(row["end"])
            words = tokens.get(clip_id, [])
            if (row["include"] != "1" or not 0 <= a < b <= len(words)
                    or " ".join(words[a:b]) != row["fact"]):
                raise ValueError(f"Invalid reference fact span for {clip_id}.")
            if any(a < end and start < b for start, end in spans[clip_id]):
                raise ValueError(f"Overlapping reference facts for {clip_id}.")
            spans[clip_id].append((a, b))
    return spans


def aligned_facts(ref_tokens, hyp_tokens, spans):
    aligned = jiwer.process_words(" ".join(ref_tokens), " ".join(hyp_tokens)).alignments[0]
    matches = [chunk for chunk in aligned if chunk.type == "equal"]
    return [any(c.ref_start_idx <= start and end <= c.ref_end_idx for c in matches)
            for start, end in spans]


def numeric_facts(ref, hyp, spans):
    if not spans:
        return []
    ref_tokens = fact_tokens(ref)
    baseline = aligned_facts(ref_tokens, fact_tokens(hyp), spans)
    with_tonnes = aligned_facts(fact_tokens(ref, True), fact_tokens(hyp, True), spans)
    return [
        {
            "fact": " ".join(ref_tokens[start:end]), "ref_token_offset": start,
            "matched": matched, "matched_distinguishing_tonnes": strict,
        }
        for (start, end), matched, strict in zip(spans, baseline, with_tonnes, strict=True)
    ]


# Speech density and listening audit

def tertiles(values):
    ordered = sorted(values)
    return tuple(ordered[math.ceil(len(ordered) * q / 3) - 1] for q in (1, 2))


def band(value, cuts):
    if value <= cuts[0]:
        return "low"
    return "mid" if value <= cuts[1] else "high"


def characterize(clips):
    rows = []
    for clip in clips:
        duration = clip["seconds"]
        count = len(surface(clip["reference"]).split())
        rows.append({
            "id": clip["id"], "recording": clip["recording"], "seconds": duration,
            "duration_error_s": abs(duration - clip["published_duration"]),
            "surface_words": count, "wpm": 60 * count / duration,
            "normalized_wpm": 60 * len(benchmark(clip["reference"]).split()) / duration,
        })
    cuts = tertiles(row["wpm"] for row in rows)
    for row in rows:
        row["band"] = band(row["wpm"], cuts)
        row["normalized_band"] = band(row["normalized_wpm"], cuts)
    return rows, cuts


def add_non_speech_bands(clips, rows):
    # Manifests prepared before VAD was added still support density-only scoring.
    if not any("non_speech_mode1" in clip or "non_speech_mode2" in clip for clip in clips):
        return None
    for clip, row in zip(clips, rows, strict=True):
        for field in ("non_speech_mode1", "non_speech_mode2"):
            value = clip.get(field)
            if not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f"Invalid {field} for {clip['id']}. Rerun prepare.")
            row[field] = value
    cuts = tertiles(row["non_speech_mode1"] for row in rows)
    for row in rows:
        row["non_speech_band"] = band(row["non_speech_mode1"], cuts)
        row["alternate_non_speech_band"] = band(row["non_speech_mode2"], cuts)
    return cuts


def non_speech_slices(rows):
    """Report WER by non-speech band, both overall and within each density band."""
    slices = []
    for density in ("all", "low", "mid", "high"):
        subset = rows if density == "all" else [r for r in rows if r["band"] == density]
        for label in ("low", "mid", "high"):
            cell = {"density_band": density, "non_speech_band": label}
            for mode, field in ((1, "non_speech_band"), (2, "alternate_non_speech_band")):
                members = [r for r in subset if r[field] == label]
                cell[f"mode{mode}_clips"] = len({r["id"] for r in members})
                for name in PUBLISHED:
                    group = [r for r in members if r["provider"] == name]
                    cell[f"mode{mode}_{name}_wer"] = weighted(group, "wer") if group else None
            slices.append(cell)
    return slices


def listening_audit(run, manifest, rows, cuts):
    """Create the blinded worksheet once so rescoring preserves human labels."""
    path = run / "listening_audit.csv"
    if not path.exists():
        rng = random.Random(SEED)
        chosen = []
        for name in ("low", "mid", "high"):
            group = [row for row in rows if row["band"] == name]
            rng.shuffle(group)
            chosen.extend(group[:6])
        rng.shuffle(chosen)
        by_id = {clip["id"]: clip for clip in manifest["clips"]}
        samples = []
        for row in chosen:
            clip = by_id[row["id"]]
            samples.append({"id": row["id"], "audio_file": f"audio/{clip['file']}",
                            "heard_words": "", "notes": ""})
        write_csv(path, ["id", "audio_file", "heard_words", "notes"], samples)
    by_id = {r["id"]: r for r in rows}
    differences, agreements, seen = [], [], set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for entry in csv.DictReader(f):
            clip_id = entry["id"]
            if clip_id not in by_id or clip_id in seen:
                raise ValueError("Unknown or duplicate clip ID in the listening audit.")
            seen.add(clip_id)
            if not entry["heard_words"].strip():
                continue
            count = int(entry["heard_words"])
            if count < 0:
                raise ValueError("A listened word count must be nonnegative.")
            row = by_id[clip_id]
            differences.append(abs(row["surface_words"] - count))
            agreements.append(band(60 * count / row["seconds"], cuts) == row["band"])
    return {
        "audited": len(agreements), "selected": len(seen),
        "agree": sum(agreements), "mean_word_count_error": mean(differences) if differences else None,
        "duration_median_error_s": median(r["duration_error_s"] for r in rows),
        "duration_max_error_s": max(r["duration_error_s"] for r in rows),
        "tokenization_agree": sum(r["band"] == r["normalized_band"] for r in rows),
    }


# Aggregate paired scores

def weighted(rows, key):
    return sum(r["seconds"] * r[key] for r in rows) / sum(r["seconds"] for r in rows)


def paired_intervals(rows):
    """Bootstrap paired WER differences by recording, preserving duration weights."""
    by_clip = defaultdict(dict)
    for row in rows:
        by_clip[row["id"]][row["provider"]] = row
    results = []
    for left, right in itertools.combinations(PUBLISHED, 2):
        grouped = defaultdict(lambda: [0.0, 0.0])
        for models in by_clip.values():
            a, b = models[left], models[right]
            group = grouped[a["recording"]]
            group[0] += a["seconds"] * (a["wer"] - b["wer"])
            group[1] += a["seconds"]
        groups = list(grouped.values())
        diff = sum(g[0] for g in groups) / sum(g[1] for g in groups)
        lo = hi = None
        if len(groups) > 1:
            draws = []
            rng = random.Random(SEED)
            for _ in range(1000):
                sample = rng.choices(groups, k=len(groups))
                draws.append(sum(g[0] for g in sample) / sum(g[1] for g in sample))
            draws.sort()
            lo, hi = draws[24], draws[974]
        results.append({"left": left, "right": right, "difference_pp": diff, "lo": lo, "hi": hi})
    return results


def load_predictions(run, clips):
    selected = {c["id"]: c["sha256"] for c in clips}
    predictions = {}
    for name in PUBLISHED:
        path = run / "predictions" / f"{name}.json"
        if not path.exists():
            raise ValueError(f"Missing predictions for {name}. Run transcribe first.")
        data = read_json(path)
        if data["config"]["provider"] != name:
            raise ValueError(f"Unexpected provider in {path.name}.")
        for clip_id, row in data["clips"].items():
            if selected.get(clip_id) != row["sha256"] or not isinstance(row["text"], str):
                raise ValueError(f"Invalid prediction or audio mismatch for {name}, {clip_id}.")
        predictions[name] = data["clips"]
    return predictions


def evaluate(run, manifest, analysis_dir=None):
    from .report import render

    out = analysis_dir if analysis_dir is not None else run / "analysis"
    out = Path(out)
    clips = manifest["clips"]
    predictions = load_predictions(run, clips)
    shared = set.intersection(*(set(p) for p in predictions.values()))
    if not shared:
        raise ValueError("No clips have predictions from all three providers.")
    metadata, cuts = characterize(clips)
    vad_cuts = add_non_speech_bands(clips, metadata)
    audit = listening_audit(run, manifest, metadata, cuts)
    labels = reference_facts(run / "reference_facts.csv", clips)
    rows, fact_rows = [], []
    for clip, meta in zip(clips, metadata, strict=True):
        clip_id = clip["id"]
        if clip_id not in shared:
            continue
        ref = clip["reference"]
        for name, by_id in predictions.items():
            hyp = by_id[clip_id]["text"]
            s, i, d, n = errors(benchmark(ref), benchmark(hyp))
            ss, si, sd, sn = errors(surface(ref), surface(hyp))
            facts = numeric_facts(ref, hyp, labels[clip_id])
            fact_rows.extend({"provider": name, "id": clip_id, **f} for f in facts)
            rows.append({
                **meta, "provider": name, "substitutions": s, "insertions": i,
                "deletions": d, "ref_tokens": n, "wer": 100 * (s + i + d) / n,
                "surface_wer": 100 * (ss + si + sd) / sn, "surface_ref_tokens": sn,
                "facts": len(facts), "correct": sum(f["matched"] for f in facts),
                "reference": ref, "prediction": hyp,
            })

    # Exclude the same audio for every provider in this sensitivity check.
    severe_ids = {r["id"] for r in rows if r["deletions"] >= 0.9 * r["ref_tokens"]}
    summary, slices = [], []
    for name, published in PUBLISHED.items():
        subset = [r for r in rows if r["provider"] == name]
        retained = [r for r in subset if r["id"] not in severe_ids]
        baseline, alternate = weighted(subset, "wer"), weighted(subset, "surface_wer")
        facts, correct = sum(r["facts"] for r in subset), sum(r["correct"] for r in subset)
        summary.append({
            "provider": name, "received": len(predictions[name]), "paired": len(subset),
            "published": published, "wer": baseline, "gap_pp": baseline - published,
            "equal_clip_wer": mean(r["wer"] for r in subset),
            "retained_clips": len(retained),
            "wer_without_severe": weighted(retained, "wer") if retained else None,
            "surface_wer": alternate, "change_pp": alternate - baseline, "correct": correct,
            "facts": facts, "recall_pct": 100 * correct / facts if facts else None,
        })
        for label in ("low", "mid", "high"):
            group = [r for r in subset if r["band"] == label]
            alternate_group = [r for r in subset if r["normalized_band"] == label]
            slices.append({
                "provider": name, "band": label, "clips": len(group),
                "minutes": sum(r["seconds"] for r in group) / 60,
                "wer": weighted(group, "wer") if group else None,
                "alternate_band_clips": len(alternate_group),
                "alternate_band_wer": weighted(alternate_group, "wer") if alternate_group else None,
            })
    intervals = paired_intervals(rows)
    for filename, data in (("scores", rows), ("metadata", metadata), ("summary", summary),
                           ("density_slices", slices), ("paired_intervals", intervals)):
        write_csv(out / f"{filename}.csv", list(data[0]), data)
    write_csv(out / "fact_matches.csv",
              ["provider", "id", "ref_token_offset", "fact", "matched", "matched_distinguishing_tonnes"],
              fact_rows)
    paired_clips = [c for c in clips if c["id"] in shared]
    vad_slices = non_speech_slices(rows) if vad_cuts else []
    if vad_slices:
        write_csv(out / "non_speech_slices.csv", list(vad_slices[0]), vad_slices)
    render(out, manifest, paired_clips, summary, slices, rows, fact_rows, intervals, audit, cuts,
           vad_cuts, vad_slices)
    print(f"Scored {len(shared)}/{len(clips)} paired clips. Report: {out / 'report.md'}")
