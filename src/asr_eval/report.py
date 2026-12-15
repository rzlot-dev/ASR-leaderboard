"""Generate a short, reproducible Markdown report and a speech-density plot."""

import io
from collections import Counter
from pathlib import Path
from statistics import median

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .storage import atomic_write

LABELS = {"deepgram": "Deepgram Nova-3", "elevenlabs": "ElevenLabs Scribe v2",
          "groq": "Groq Whisper Large v3 Turbo"}


def density_plot(path, slices):
    fig = Figure(figsize=(7.5, 4), layout="constrained")
    ax = fig.subplots()
    bands = ["low", "mid", "high"]
    for name, label in LABELS.items():
        points = {r["band"]: r["wer"] for r in slices if r["provider"] == name}
        ax.plot(bands, [points[b] for b in bands], marker="o", label=label)
    ax.set(xlabel="Reference words per minute of clip time (tertiles)",
           ylabel="Duration-weighted WER (%)", ylim=(0, None))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    buffer = io.BytesIO()
    FigureCanvasAgg(fig).print_png(buffer)
    atomic_write(path, buffer.getvalue())


def non_speech_section(clips, cuts, slices):
    from .analysis import band

    primary = [c["non_speech_mode1"] for c in clips]
    alternate = [c["non_speech_mode2"] for c in clips]
    pairs = list(zip(primary, alternate, strict=True))
    same = sum(band(a, cuts) == band(b, cuts) for a, b in pairs)
    typical_change = 100 * median(abs(a - b) for a, b in pairs)
    lines = [
        "", "### Non-speech fraction", "",
        "WebRTC VAD scored each complete clip in 20 ms frames, including leading and trailing "
        "audio. The fraction is the share of clip time the detector labeled non-speech. "
        "Background sounds and silence can both contribute. This is computed metadata for "
        "characterizing and slicing the benchmark; it is not a human-verified segment boundary.",
        "", f"Median non-speech time was {median(primary):.1%} in mode 1 and {median(alternate):.1%} "
        f"in the more aggressive mode 2. The median absolute change per clip was {typical_change:.1f} "
        f"percentage points. Using the mode 1 tertile cutoffs ({cuts[0]:.1%} and {cuts[1]:.1%}) "
        f"for both settings, {same}/{len(clips)} clips ({same / len(clips):.1%}) kept their band.",
        "", "Each entry below shows mode 1 / mode 2. WER is duration-weighted.", "",
        "| Non-speech band | Clips | Deepgram WER | ElevenLabs WER | Groq WER |",
        "|---|---:|---:|---:|---:|",
    ]
    joint_agree = 0
    joint_compared = 0
    for cell in slices:
        scores = [[cell[f"mode{mode}_{name}_wer"] for name in LABELS] for mode in (1, 2)]
        if cell["density_band"] == "all":
            entries = [" / ".join("—" if v is None else f"{v:.2f}%" for v in pair)
                       for pair in zip(*scores)]
            lines.append(f"| {cell['non_speech_band']} | {cell['mode1_clips']} / {cell['mode2_clips']} | "
                         + " | ".join(entries) + " |")
        elif cell["mode1_clips"] and cell["mode2_clips"]:
            ranks = [[sum(other < value for other in values) for value in values] for values in scores]
            joint_agree += ranks[0] == ranks[1]
            joint_compared += 1
    if joint_compared:
        lines.extend(["", f"Crossing speech density with non-speech fraction, the provider ordering "
                      f"agreed across VAD modes in {joint_agree}/{joint_compared} cells populated under "
                      "both settings. Rescoring writes both sets of counts and WERs to "
                      "`non_speech_slices.csv`. These comparisons measure sensitivity to detector "
                      "settings. Individual pause boundaries have no independent labels here."])
    low_low = next(c for c in slices if c["density_band"] == c["non_speech_band"] == "low")
    if low_low["mode1_clips"] and low_low["mode2_clips"]:
        lines.extend(["", f"The low-density, low-non-speech group contained {low_low['mode1_clips']} "
                      f"clips in mode 1 and {low_low['mode2_clips']} in mode 2. Deepgram measured "
                      f"{low_low['mode1_deepgram_wer']:.2f}% / {low_low['mode2_deepgram_wer']:.2f}% "
                      f"WER and ElevenLabs measured {low_low['mode1_elevenlabs_wer']:.2f}% / "
                      f"{low_low['mode2_elevenlabs_wer']:.2f}%. Keep one baseline for now. "
                      "This group was identified after looking at the results, its membership changes "
                      "with the detector, and its word density requires a reference transcript that "
                      "would be unavailable when routing a new recording."])
    return lines


def render(out: Path, manifest, paired, summary, slices, rows, fact_rows, intervals, audit, cuts,
           vad_cuts, vad_slices):
    density_plot(out / "density.png", slices)
    total, n = len(manifest["clips"]), len(paired)
    paired_minutes = sum(clip["seconds"] for clip in paired) / 60
    recordings = len({clip["recording"] for clip in paired})
    reference_words = sum(row["ref_tokens"] for row in rows if row["provider"] == "deepgram")
    baseline_order = sorted(summary, key=lambda row: row["wer"])
    surface_order = sorted(summary, key=lambda row: row["surface_wer"])
    coverage = (f"All three systems returned transcripts for {n} of {total} selected clips. "
                f"The comparison covers {paired_minutes:.1f} minutes from {recordings} source recordings, "
                f"with {reference_words:,} benchmark-normalized reference words.")
    if total < manifest["population"]:
        coverage += f" This run used a duration-stratified sample from {manifest['population']} clips."
        selection = "The published VoxPopuli scores use the full split, so sampling can affect the gap."
    else:
        selection = ("The complete public VoxPopuli split accounts for 25% of the Artificial "
                     "Analysis index. Using all 628 clips removes clip-selection uncertainty for "
                     "this component. It measures short English parliamentary speech.")
    best = baseline_order[0]
    leaders = [LABELS[s["provider"]] for s in summary if s["wer"] == best["wer"]]
    decision = (f"Use **{leaders[0]}** as the accuracy baseline for the next comparison "
                f"({best['wer']:.2f}% duration-weighted word error rate on VoxPopuli)."
                if len(leaders) == 1 else
                f"{' and '.join(leaders)} tied at {best['wer']:.2f}% duration-weighted WER.")
    lines = [
        "# Which provider should be the general English transcription baseline?",
        "",
        decision + " The evidence comes from short English parliamentary recordings. A challenger "
        "should beat this system on a representative sample of the product’s audio. The primary "
        "measure is word error rate (WER).",
        "", "## 1. Recreate the leaderboard", "",
        selection, "", coverage,
        "",
        "Each provider received identical WAVs. The published aggregation gives each clip’s WER "
        "a weight proportional to its duration. The saved predictions record the request settings.",
        "",
        "| System | Returned / selected | Published WER | Measured WER | Gap (pp) | Surface WER | Change (pp) | Numeric facts recalled |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary:
        recall = f"{s['correct']}/{s['facts']} ({s['recall_pct']:.1f}%)" if s["facts"] else "No eligible facts"
        lines.append(f"| {LABELS[s['provider']]} | {s['received']}/{total} | {s['published']:.2f}% | "
                     f"{s['wer']:.2f}% | {s['gap_pp']:+.2f} | {s['surface_wer']:.2f}% | "
                     f"{s['change_pp']:+.2f} | {recall} |")
    lines.extend([
        "", "Published scores cover the full cleaned VoxPopuli set. The baseline approximates the "
        "published Whisper-based normalization. The change column shows the effect of applying "
        "surface rules to the same transcripts.",
    ])
    for provider, label in LABELS.items():
        severe = [row for row in rows if row["provider"] == provider
                  and row["deletions"] >= 0.9 * row["ref_tokens"]]
        if severe:
            contribution = sum(row["seconds"] * row["wer"] for row in severe) / (paired_minutes * 60)
            common, count = Counter(row["prediction"].strip() for row in severe).most_common(1)[0]
            lines.extend(["", f"{label} deleted at least 90% of the reference words on {len(severe)} "
                          f"clips. Those clips contributed {contribution:.2f} percentage points to "
                          f"its total WER. The most common transcript among them was {common!r}, "
                          f"returned {count} times. These responses are part of the headline score."])
    lines.extend([
        "", "### Would the choice survive a different weighting or a few extreme failures?", "",
        "Equal weighting asks what happens on a typical clip. The last column removes every clip "
        "where any provider deleted at least 90% of the reference words, then scores all three on "
        "the same remaining audio. This retrospective check favors a provider with extreme "
        "failures. Those failures still count in the baseline decision.", "",
        f"| System | Equal weight per clip | Duration-weighted WER on the {best['retained_clips']} retained clips |",
        "|---|---:|---:|",
    ])
    for s in baseline_order:
        retained = "—" if s["wer_without_severe"] is None else f"{s['wer_without_severe']:.2f}%"
        lines.append(f"| {LABELS[s['provider']]} | {s['equal_clip_wer']:.2f}% | {retained} |")
    if len(leaders) == 1 and best["retained_clips"]:
        wins_both = all(best[key] < other[key] for other in baseline_order[1:]
                        for key in ("equal_clip_wer", "wer_without_severe"))
        if wins_both:
            lines.extend(["", f"{leaders[0]} still had the lowest WER under both checks."])
    lines.extend([
        "", "### Paired differences", "",
        "Intervals use 1,000 paired resamples of source recordings. They describe variation across "
        "recordings. The fixed benchmark score itself is deterministic for a given transcript cache.",
        "", "| WER difference (first minus second) | Difference (pp) | Bootstrap 95% interval (pp) |",
        "|---|---:|---:|",
    ])
    for item in intervals:
        interval = "Insufficient recordings" if item["lo"] is None else f"{item['lo']:+.2f} to {item['hi']:+.2f}"
        lines.append(f"| {LABELS[item['left']]} minus {LABELS[item['right']]} | {item['difference_pp']:+.2f} | {interval} |")
    lines.extend([
        "", "## 2. Test normalization", "",
        "The baseline uses Whisper’s English normalizer plus explicit rules for whole-hour "
        "times and the spelling of “totalled.” The surface rules standardize case, ordinary "
        "punctuation, and whitespace while retaining fillers, contractions, and numeric forms. "
        "Both policies score the same saved transcripts.", "",
    ])
    if baseline_order != surface_order:
        surface_names = ", ".join(LABELS[row["provider"]] for row in surface_order)
        lines.extend([f"Surface normalization changed the order. From lowest to highest WER, "
                      f"the providers were {surface_names}.", ""])
    else:
        lines.extend(["Surface normalization preserved the WER ranking.", ""])
    r = max(rows, key=lambda row: abs(row["surface_wer"] - row["wer"]))
    if r["wer"] != r["surface_wer"]:
        lines.extend([f"**{LABELS[r['provider']]}** on `{r['id']}` scored {r['wer']:.2f}% "
                      f"under baseline rules and {r['surface_wer']:.2f}% under surface rules.", "",
                      f"> Reference — {r['reference']}", "", f"> Prediction — {r['prediction']}"])
    else:
        lines.append("Both policies gave the same WER on every paired clip.")
    lines.extend([
        "", "## 3. Measure numeric fact recall", "",
        "Numeric recall counts aligned reference spans for years and quantities with supported units. "
        "For an extraction team, a lost year can change a structured record even on a low-WER clip. "
        "Invented numbers and mistakes elsewhere in the claim fall outside this metric.",
    ])
    if summary[0]["facts"]:
        most_correct = max(s["correct"] for s in summary)
        leaders = [LABELS[s["provider"]] for s in summary if s["correct"] == most_correct]
        fact_clips = len({f["id"] for f in fact_rows})
        lines.extend(["", "This diagnostic should be read as evidence for numeric fact fidelity, "
                      "not as an independently benchmarked provider ranking. "
                      f"The highest recall was {most_correct}/{summary[0]['facts']} "
                      f"for {', '.join(leaders)}. The inventory covers {fact_clips} clips."])
        changed = [f for f in fact_rows if f["matched"] != f["matched_distinguishing_tonnes"]]
        if changed:
            strict_counts = Counter(f["provider"] for f in fact_rows if f["matched_distinguishing_tonnes"])
            counts = ", ".join(f"{LABELS[s['provider']]} {strict_counts[s['provider']]}/{s['facts']}"
                               for s in baseline_order)
            lines.extend(["", "The baseline normalizer treats *tonnes* and *tons* as equivalent. "
                          f"Keeping those written units distinct on the same inventory gives {counts}. "
                          f"One affected clip is `{changed[0]['id']}`. This tests fidelity to the "
                          "written reference. The audio alone can leave the intended unit ambiguous."])
    missed = {(fact["id"], fact["provider"]): fact["fact"]
              for fact in fact_rows if not fact["matched"]}
    if missed:
        example = min((row for row in rows if (row["id"], row["provider"]) in missed),
                      key=lambda row: row["wer"])
        fact = missed[example["id"], example["provider"]]
        lines.extend(["", f"On clip `{example['id']}`, {LABELS[example['provider']]} missed the "
                      f"reference value `{fact}` with {example['wer']:.2f}% clip WER.", "",
                      f"> Reference — {example['reference']}", "",
                      f"> Transcript — {example['prediction']}"])
    lines.extend([
        "", "## 4. Check metadata reliability", "",
        f"Low density ends at {cuts[0]:.1f} words/minute and mid density ends at {cuts[1]:.1f}. "
        "Reference word density is a diagnostic metadata feature: it uses reference word counts "
        "divided by measured clip duration, and therefore includes pauses and may not describe "
        "how a new recording is likely to sound. It is useful for slicing saved results, not for "
        "routing an unseen clip.",
        "", "![WER by reference speech density](density.png)", "",
        f"Across {total} clips, the median absolute difference between decoded and published duration "
        f"was {audit['duration_median_error_s']:.4f} seconds (maximum {audit['duration_max_error_s']:.4f}). "
        f"Using benchmark-normalized word counts with the original boundaries kept "
        f"{audit['tokenization_agree']}/{total} clips in the same band. "
        "Rescoring generates `density_slices.csv` with WER under both band assignments.",
    ])
    if audit["audited"]:
        lines.append(f"Independent listening counts agreed on the density band for {audit['agree']}/"
                     f"{audit['audited']} reviewed clips. Mean absolute count error was "
                     f"{audit['mean_word_count_error']:.1f} words.")
    if vad_slices:
        lines.extend(non_speech_section(manifest["clips"], vad_cuts, vad_slices))
    lines.extend([
        "", "## Limitations, automation, and AI use", "",
        "Differences from the published scores can reflect changes to hosted model versions, "
        "provider options, and approximations in the baseline normalizer. The available published "
        "aggregate leaves the cause of individual discrepancies unresolved.",
        "", "**What would change the recommendation?** Compare the baseline and challenger on "
        "held-out recordings from the intended use case. Set the weighting before opening the "
        "transcripts. Switch the accuracy baseline if the paired 95% interval for challenger "
        "minus baseline WER lies below zero, then review severe deletions before a release decision.",
        "", "For automation, freeze the manifest and reference facts, collect fresh transcripts, "
        "and flag changes in paired WER, severe deletions, and numeric misses for review.",
        "", "**Contributions.** Reza chose the general-transcription baseline question, set up "
        "provider access, and asked for a reproducible alternative to the listening worksheet. "
        "Codex wrote the implementation, ran the analyses, screened reference-only numeric "
        "candidates, and drafted the report. The measurements use actual provider "
        "responses and published reference transcripts.",
        "", "[Artificial Analysis leaderboard](https://artificialanalysis.ai/speech-to-text/non-streaming) · "
        "[Scoring methodology](https://artificialanalysis.ai/methodology/speech-to-text) · "
        "[Per-dataset scores](https://benchlm.ai/voice-benchmarks/artificial-analysis-speech-to-text) · "
        "[VoxPopuli release](https://huggingface.co/datasets/ArtificialAnalysis/VoxPopuli-Cleaned-AA)",
    ])
    atomic_write(out / "report.md", ("\n".join(lines) + "\n").encode("utf-8"))
