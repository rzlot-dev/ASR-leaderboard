# Which provider should be the general English transcription baseline?

Use **ElevenLabs Scribe v2** as the accuracy baseline for the next comparison (1.58% duration-weighted word error rate on VoxPopuli). The evidence comes from short English parliamentary recordings. A challenger should beat this system on a representative sample of the product’s audio. The primary measure is word error rate (WER).

## 1. Recreate the leaderboard

The complete public VoxPopuli split accounts for 25% of the Artificial Analysis index. Using all 628 clips removes clip-selection uncertainty for this component. It measures short English parliamentary speech.

All three systems returned transcripts for 628 of 628 selected clips. The comparison covers 118.7 minutes from 347 source recordings, with 17,784 benchmark-normalized reference words.

Each provider received identical WAVs. The published aggregation gives each clip’s WER a weight proportional to its duration. The saved predictions record the request settings.

| System | Returned / selected | Published WER | Measured WER | Gap (pp) | Surface WER | Change (pp) | Numeric facts recalled |
|---|---:|---:|---:|---:|---:|---:|---:|
| Deepgram Nova-3 | 628/628 | 2.95% | 2.23% | -0.72 | 3.96% | +1.73 | 35/38 (92.1%) |
| ElevenLabs Scribe v2 | 628/628 | 1.74% | 1.58% | -0.16 | 2.50% | +0.92 | 38/38 (100.0%) |
| Groq Whisper Large v3 Turbo | 628/628 | 3.97% | 5.74% | +1.77 | 6.79% | +1.05 | 34/38 (89.5%) |

Published scores cover the full cleaned VoxPopuli set. The baseline approximates the published Whisper-based normalization. The change column shows the effect of applying surface rules to the same transcripts.

Groq Whisper Large v3 Turbo deleted at least 90% of the reference words on 17 clips. Those clips contributed 3.19 percentage points to its total WER. The most common transcript among them was 'Thank you.', returned 16 times. These responses are part of the headline score.

### Would the choice survive a different weighting or a few extreme failures?

Equal weighting asks what happens on a typical clip. The last column removes every clip where any provider deleted at least 90% of the reference words, then scores all three on the same remaining audio. This retrospective check favors a provider with extreme failures. Those failures still count in the baseline decision.

| System | Equal weight per clip | Duration-weighted WER on the 611 retained clips |
|---|---:|---:|
| ElevenLabs Scribe v2 | 1.54% | 1.58% |
| Deepgram Nova-3 | 2.19% | 2.19% |
| Groq Whisper Large v3 Turbo | 5.25% | 2.63% |

ElevenLabs Scribe v2 still had the lowest WER under both checks.

### Paired differences

Intervals use 1,000 paired resamples of source recordings. They describe variation across recordings. The fixed benchmark score itself is deterministic for a given transcript cache.

| WER difference (first minus second) | Difference (pp) | Bootstrap 95% interval (pp) |
|---|---:|---:|
| Deepgram Nova-3 minus ElevenLabs Scribe v2 | +0.65 | +0.39 to +0.93 |
| Deepgram Nova-3 minus Groq Whisper Large v3 Turbo | -3.51 | -5.28 to -2.08 |
| ElevenLabs Scribe v2 minus Groq Whisper Large v3 Turbo | -4.16 | -5.99 to -2.75 |

## 2. Test normalization

The baseline uses Whisper’s English normalizer plus explicit rules for whole-hour times and the spelling of “totalled.” The surface rules standardize case, ordinary punctuation, and whitespace while retaining fillers, contractions, and numeric forms. Both policies score the same saved transcripts.

Surface normalization preserved the WER ranking.

**Deepgram Nova-3** on `20110707-0900-PLENARY-3-en_20110707-09:00:34_2` scored 0.00% under baseline rules and 33.33% under surface rules.

> Reference — Each year more than 18 million people receive more than 440,000 tonnes of food distributed under this program.

> Prediction — each year more than eighteen million people receive more than four hundred forty thousand tons of food distributed under this program

## 3. Measure numeric fact recall

Numeric recall counts aligned reference spans for years and quantities with supported units. For an extraction team, a lost year can change a structured record even on a low-WER clip. Invented numbers and mistakes elsewhere in the claim fall outside this metric.

This diagnostic should be read as evidence for numeric fact fidelity, not as an independently benchmarked provider ranking. The highest recall was 38/38 for ElevenLabs Scribe v2. The inventory covers 36 clips.

The baseline normalizer treats *tonnes* and *tons* as equivalent. Keeping those written units distinct on the same inventory gives ElevenLabs Scribe v2 37/38, Deepgram Nova-3 34/38, Groq Whisper Large v3 Turbo 33/38. One affected clip is `20110707-0900-PLENARY-3-en_20110707-09:00:34_2`. This tests fidelity to the written reference. The audio alone can leave the intended unit ambiguous.

On clip `20110202-0900-PLENARY-10-en_20110202-17:23:04_1`, Deepgram Nova-3 missed the reference value `2015` with 4.76% clip WER.

> Reference — 2015. As a rule, interconnections are absent in those Member States where natural gas sector is dominated by an incumbent operator.

> Transcript — thousand fifteen as a rule interconnections are absent in those member states where natural gas sector is dominated by an incumbent operator

## 4. Check metadata reliability

Low density ends at 139.5 words/minute and mid density ends at 162.9. Reference word density is a diagnostic metadata feature: it uses reference word counts divided by measured clip duration, and therefore includes pauses and may not describe how a new recording is likely to sound. It is useful for slicing saved results, not for routing an unseen clip.

![WER by reference speech density](density.png)

Across 628 clips, the median absolute difference between decoded and published duration was 0.0000 seconds (maximum 0.0000). Using benchmark-normalized word counts with the original boundaries kept 597/628 clips in the same band. Rescoring generates `density_slices.csv` with WER under both band assignments.

### Non-speech fraction

WebRTC VAD scored each complete clip in 20 ms frames, including leading and trailing audio. The fraction is the share of clip time the detector labeled non-speech. Background sounds and silence can both contribute. This is computed metadata for characterizing and slicing the benchmark; it is not a human-verified segment boundary.

Median non-speech time was 5.0% in mode 1 and 7.1% in the more aggressive mode 2. The median absolute change per clip was 2.1 percentage points. Using the mode 1 tertile cutoffs (3.7% and 7.1%) for both settings, 414/628 clips (65.9%) kept their band.

Each entry below shows mode 1 / mode 2. WER is duration-weighted.

| Non-speech band | Clips | Deepgram WER | ElevenLabs WER | Groq WER |
|---|---:|---:|---:|---:|
| low | 210 / 96 | 2.20% / 2.41% | 1.75% / 1.93% | 6.62% / 6.19% |
| mid | 209 / 217 | 2.36% / 2.29% | 1.62% / 1.62% | 5.39% / 7.31% |
| high | 209 / 315 | 2.13% / 2.13% | 1.37% / 1.44% | 5.19% / 4.50% |

Crossing speech density with non-speech fraction, the provider ordering agreed across VAD modes in 9/9 cells populated under both settings. Rescoring writes both sets of counts and WERs to `non_speech_slices.csv`. These comparisons measure sensitivity to detector settings. Individual pause boundaries have no independent labels here.

The low-density, low-non-speech group contained 45 clips in mode 1 and 14 in mode 2. Deepgram measured 1.40% / 0.78% WER and ElevenLabs measured 1.74% / 1.30%. Keep one baseline for now. This group was identified after looking at the results, its membership changes with the detector, and its word density requires a reference transcript that would be unavailable when routing a new recording.

## Limitations, automation, and AI use

Differences from the published scores can reflect changes to hosted model versions, provider options, and approximations in the baseline normalizer. The available published aggregate leaves the cause of individual discrepancies unresolved.

**What would change the recommendation?** Compare the baseline and challenger on held-out recordings from the intended use case. Set the weighting before opening the transcripts. Switch the accuracy baseline if the paired 95% interval for challenger minus baseline WER lies below zero, then review severe deletions before a release decision.

For automation, freeze the manifest and reference facts, collect fresh transcripts, and flag changes in paired WER, severe deletions, and numeric misses for review.

**Contributions.** Reza chose the general-transcription baseline question, set up provider access, and asked for a reproducible alternative to the listening worksheet. Codex wrote the implementation, ran the analyses, screened reference-only numeric candidates, and drafted the report. The measurements use actual provider responses and published reference transcripts.

[Artificial Analysis leaderboard](https://artificialanalysis.ai/speech-to-text/non-streaming) · [Scoring methodology](https://artificialanalysis.ai/methodology/speech-to-text) · [Per-dataset scores](https://benchlm.ai/voice-benchmarks/artificial-analysis-speech-to-text) · [VoxPopuli release](https://huggingface.co/datasets/ArtificialAnalysis/VoxPopuli-Cleaned-AA)
