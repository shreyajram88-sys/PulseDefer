# PulseDefer: build spec

A streaming ECG beat classifier that defers uncertain beats to a human.
Research demo, not a medical device. This replaces the original PDF blueprint.

## Decisions

| Area | Decision |
|---|---|
| Classes | N, S, V (F merged into V; Q dropped; F recall reported separately) |
| Development data | MIT-BIH DS1 without record 201 (21) + SVDB (78): about 60 train / 9 validation / 30 calibration |
| Locked tests | MIT-BIH DS2 (22 records) and INCART (75 records, grouped into 32 patients), one run each after config freeze |
| Leakage rule | Splits are disjoint by **subject**, not record. Records 201 and 202 are the same person |
| Pipeline | One causal module for training and serving: filter, R-peak detection, running normalization, past-only RR features |
| Window | 126 samples before R, 180 after, at 360 Hz (306 samples, 0.85 s) |
| Model | Small 1D ResNet + RR features, cross-entropy; gradient-boosting baseline |
| Deferral | Top probability at least 0.992 plus the 120 bpm rule and the signal-quality gate. Replaced class-conditional LAC after a comparison (Phase 4 results) |
| Unreadable signal | Signal-quality gate (`signal/quality.py`): one verdict per second from the last 10 s; beats in unreadable signal are always deferred |
| Noise | Real NSTDB `bw`, `ma`, `em`, injected before filtering; separate time segments for training and testing |
| Headline metric | Silent error rate: share of all beats automated and wrong, against SNR |
| Explainability | Each deferred beat carries its reasons. The planned CAM was dropped (Phase 6) |

PulseDefer makes no formal coverage guarantee. Error and deferral rates are measured.

## Data facts found in Phase 1

- SVDB is sampled at 128 Hz and names its leads only `ECG1`/`ECG2`. Both sources need
  resampling to 360 Hz and the same low-pass limit, or the model can learn the database.
- SVDB has no subject IDs. We assume one subject per record; this cannot be verified.
- One patient holds 75% of validation S beats, so model selection must average metrics
  per patient as well as over beats.
- Calibration has 26 subjects with S beats and 25 with V beats (minimum 9).

## Phase 2 results

Detector settings were chosen on training patients; validation patients were run once.

| Split | Sensitivity | Precision | N missed | S missed | V missed |
|---|---|---|---|---|---|
| Train (60) | 99.79% | 99.79% | 0.14% | 0.07% | 1.12% |
| Validation (9) | 99.95% | 99.70% | 0.01% | 0.08% | 0.45% |

- Report missed beats by class. The first settings scored 99.4% overall but missed 4.9% of V beats.
- Missed beats never reach the deferral step, so final results must count them as silent errors.
- The low detection threshold (0.08) was kept under noise; the Phase 5 gate covers the misses.
- A beat is ready 500 ms after its R peak (95th percentile, before inference).

## Phase 3 baseline results

Gradient-boosted trees on 4 timing and 39 shape features. Settings were chosen by
5-fold patient-level cross-validation on training patients (`both_sqrt`). Detector
misses and false detections count as errors.

| Result | Macro-F1 (95% patient interval) | S sensitivity / precision | V sensitivity / precision |
|---|---|---|---|
| **Cross-validation, 60 patients (score to beat)** | **0.798 (0.745-0.846)** | 0.618 / 0.590 | 0.821 / 0.814 |
| Cross-validation before `rr_resting_ratio` | 0.774 (0.721-0.827) | 0.588 / 0.512 | 0.819 / 0.798 |
| Validation, 9 patients | 0.607 (0.552-0.726) | 0.152 / 0.480 | 0.643 / 0.649 |

- `rr_resting_ratio` divides each interval by the upper quartile of the last 100. It was
  picked from three candidates on training patients; paired macro-F1 gain 0.024 (0.006-0.046).
- Validation has now been scored twice: before and after this feature.
- **Known limitation: sustained fast rhythm.** S beats that follow another S beat are found
  38% of the time in cross-validation (35% before), against 66% for other S beats. Svdb-865
  did not improve (35 of 1,816 found): fast beats fill its whole 100-beat reference. Timing
  relative to the past cannot solve this alone. Test rhythm context in the CNN, and check
  in Phase 4 whether these beats are at least deferred.
- Compare models mainly on cross-validation (same folds; `processed/baseline_oof.npy` in the
  data folder). Nine validation patients are too few to rank models.
- F beats are called V only 43% of the time; most of them come from record 208.

## Phase 3 network results

`single` sees one beat; `memory` adds a causal GRU over past beats. Three seeds averaged,
same patient folds as the baseline, 60 training patients.

| Model | Macro-F1 (95% patient interval) | S found in runs | S found elsewhere | V sensitivity / precision |
|---|---|---|---|---|
| Baseline | 0.798 (0.745-0.846) | 38% | 66% | 0.821 / 0.814 |
| Network, `single` | 0.757 (0.697-0.817) | 48% | 69% | 0.828 / 0.663 |
| Network, `memory` | 0.811 (0.758-0.859) | 67% | 74% | 0.786 / 0.873 |
| **Network, `memory_typical` (in use)** | **0.817 (0.766-0.865)** | **67%** | **73%** | **0.822 / 0.846** |

- Memory clearly beats `single` (gain interval 0.025 to 0.081). Its overall gain over the
  baseline is not settled (-0.010 to 0.037); the gain on S beats in runs is the reason to use it.
- `memory_typical` adds a channel holding the beat minus the patient's typical beat (median of
  the last 40, past only). V beats change shape and S beats mostly do not. It was adopted by a
  rule fixed beforehand: better macro-F1 and V recall, at most 2 points lost on S in runs.
- Its gain over `memory` is not statistically settled (macro-F1 -0.018 to 0.032, V recall
  -0.010 to 0.095). Training patients with under half their V beats found fell from 11 to 6 of 41.
- Validation macro-F1 is 0.665 (0.600-0.835); `memory` had 0.620 and the baseline 0.607.
- Svdb-865 is still not classified: 52 of 1,816 S beats are called S (125 with `memory`).
- Train on mains power. On battery the GPU ran at 292 of 3,090 MHz.

## Phase 4 results: choosing the deferral policy

**In use:** automate a beat only if the signal is readable (Phase 5 gate), the network's top
probability is at least 0.992, and it is not an N during a sustained rhythm above 120 bpm.
Everything else is deferred. The table was recomputed with the gate under every policy.

Cut-offs were set on the 30 calibration patients. The criterion, fixed before looking, was the
lowest mean of S and V silent error rates at a 20% deferral budget. Each cell is deferral /
silent errors on all beats / S / V, in percent, with detector misses included.

| Policy, budget | Calibration | Validation (report only) |
|---|---|---|
| Confidence, 10% | 10.0 / 0.60 / 2.6 / 1.6 | 17.1 / 0.25 / 1.3 / 2.1 |
| Confidence, 15% | 14.9 / 0.21 / 1.5 / 0.7 | 19.9 / 0.13 / 0.8 / 1.1 |
| Confidence, 20% | 20.0 / 0.09 / 0.6 / 0.5 | 23.0 / 0.08 / 0.4 / 1.0 |
| Confidence + 120 bpm, 10% | 10.0 / 0.60 / 2.3 / 1.7 | 17.6 / 0.24 / 1.2 / 2.0 |
| Confidence + 120 bpm, 15% | 15.0 / 0.21 / 1.5 / 0.7 | 20.3 / 0.13 / 0.8 / 1.1 |
| **Confidence + 120 bpm, 20%** | **20.0 / 0.09 / 0.6 / 0.5** | **23.3 / 0.08 / 0.4 / 1.0** |
| LAC + 120 bpm, 10% | 9.5 / 2.13 / 2.2 / 0.9 | 17.8 / 0.53 / 1.3 / 1.2 |
| LAC + 120 bpm, 15% | 14.9 / 1.93 / 1.4 / 0.7 | 21.3 / 0.31 / 0.7 / 1.0 |
| LAC + 120 bpm, 20% | 18.7 / 1.75 / 1.2 / 0.6 | 24.1 / 0.19 / 0.6 / 0.9 |

![Silent errors against deferral](reports/risk_coverage.png)

- **Confidence narrowly beats conformal.** S/V silent errors on calibration are lower by 0.04 to
  0.95 points (paired). Conformal also makes many more N errors, because it spends its budget
  balancing classes.
- **The 120 bpm rule is now mostly redundant.** At the 20% budget it changes no S or V silent error,
  because the gate already defers much of svdb-865, the patient it was designed after. It stays as
  a safety rule that does not depend on the gate.
- **PulseDefer makes no formal coverage guarantee.**
- **The deferral budget does not transfer exactly:** 20% on calibration is 23.3% on validation.

### V recall on validation patients

| Patient | V beats | Before | Now | Baseline | Missed V called S | Deferred |
|---|---|---|---|---|---|---|
| mitdb-118 | 16 | 0% | 38% | 25% | 10 of 10 | 100% |
| svdb-806 | 31 | 13% | 97% | 39% | 0 of 1 | 90% |
| svdb-858 | 1 | 100% | 100% | 100% | 0 of 0 | 0% |
| svdb-862 | 23 | 35% | 70% | 83% | 6 of 7 | 100% |
| svdb-865 | 232 | 92% | 91% | 95% | 1 of 21 | 65% |
| svdb-866 | 446 | 26% | 57% | 49% | 121 of 190 | 100% |
| svdb-880 | 141 | 32% | 19% | 71% | 96 of 114 | 100% |

- Recall of all V beats rose from 43% to 61% (precision 91%), counting beats never detected.
- Svdb-880 got worse and mitdb-118 is still poor. 234 of the 343 remaining misses are called S.
- 5 of those misses are automated; the rest are deferred.
- These patients have now been scored several times, so treat validation as optimistic.

## Phase 5 signal-quality gate

A missed beat never reaches the deferral step, so a human must be told that the stretch itself
cannot be trusted. Once a second the gate looks at the last 10 s and marks it UNREADABLE if

- fuzz: power at 20-40 Hz is more than 0.8457 times the power at 5-15 Hz, or
- contrast: heartbeats (97th percentile of slope energy) are less than 16.1 times the quiet
  level (40th percentile), or
- the lead is flat.

It uses past samples only and adds no delay: a beat takes the latest verdict when its window ends.
Missed beats inside marked stretches no longer count as silent.

**How the limits were set.** Rule fixed beforehand: give up the least clean time (1%, 2% or 5%)
that marks at least 90% of beats missed at 0 dB in muscle and electrode noise. Training patients
with the development half of the noise chose 1% (92.4% marked). Clean calibration
recordings then set the two limits.

- Kurtosis, low-frequency power, beat-shape agreement and fitted combinations were also tried.
  Fuzz and contrast were chosen because each covers the noise the other misses.
- **Known limitation: fast rhythm looks noisy.** The first version used the median as the quiet
  level and marked 42% of clean training beats above 120 bpm. The 40th percentile cut that to
  17%. The bias was first noticed on validation patient svdb-865, but measured and reduced
  on training patients.
- Svdb-865 is still marked 43% of the time without added noise. Its beats go to a human either
  way, but "unreadable" is the wrong reason; the demo should say "fast rhythm" there.
- The first version scores better in the validation noise test (0.4% against 4.2% silent errors in
  electrode motion at 0 dB). It was not restored, because that would be tuning on validation.
- Movement noise must fill most of the 10 s window, so the gate reacts after about 6 to 8 s.

## Phase 5 noise stress test

Real NSTDB noise is added to the raw signal of the 9 validation patients before the live
pipeline. The policy is frozen. SNR follows PhysioNet's `nst` definition. Noise covers the whole
recording and comes from the second half of each noise file, which the gate never saw.
"Without gate" uses the same cut-off with the gate switched off.

| Noise | SNR | Silent errors without gate | Silent errors | Deferred | Time unreadable | V silent errors | Macro-F1 |
|---|---|---|---|---|---|---|---|
| None added | - | 0.08% | 0.08% | 23.3% | 4.8% | 1.0% | 0.665 |
| Baseline wander | 24 dB | 0.08% | 0.08% | 23.7% | 4.8% | 1.0% | 0.659 |
| Baseline wander | 18 dB | 0.08% | 0.08% | 24.2% | 4.8% | 1.0% | 0.650 |
| Baseline wander | 12 dB | 0.14% | 0.14% | 25.7% | 4.8% | 1.2% | 0.606 |
| Baseline wander | 6 dB | 0.29% | 0.27% | 29.8% | 5.5% | 1.8% | 0.541 |
| Baseline wander | 0 dB | 1.01% | 0.73% | 40.3% | 13.0% | 1.9% | 0.459 |
| Baseline wander | -6 dB | 3.33% | 0.95% | 61.0% | 34.9% | 3.8% | 0.360 |
| Muscle | 24 dB | 0.09% | 0.09% | 24.1% | 4.8% | 1.1% | 0.644 |
| Muscle | 18 dB | 0.07% | 0.07% | 25.5% | 4.8% | 1.1% | 0.610 |
| Muscle | 12 dB | 0.22% | 0.15% | 41.2% | 12.9% | 1.3% | 0.511 |
| Muscle | 6 dB | 2.74% | 0.79% | 75.9% | 56.6% | 1.2% | 0.405 |
| Muscle | 0 dB | 13.29% | 0.68% | 93.6% | 88.9% | 1.7% | 0.307 |
| Muscle | -6 dB | 30.91% | 0.37% | 98.3% | 96.9% | 0.6% | 0.236 |
| Electrode motion | 24 dB | 0.10% | 0.10% | 27.4% | 4.8% | 1.1% | 0.645 |
| Electrode motion | 18 dB | 0.08% | 0.07% | 34.5% | 5.0% | 0.8% | 0.603 |
| Electrode motion | 12 dB | 0.25% | 0.13% | 56.5% | 9.6% | 1.1% | 0.442 |
| Electrode motion | 6 dB | 3.19% | 1.11% | 85.7% | 37.2% | 1.8% | 0.309 |
| Electrode motion | 0 dB | 17.06% | 4.17% | 97.8% | 69.6% | 4.5% | 0.223 |
| Electrode motion | -6 dB | 34.75% | 12.31% | 98.5% | 63.1% | 14.3% | 0.166 |

![Noise stress test](reports/noise_stress.png)

- At 0 dB, silent errors fall from 13.3% to 0.7% in muscle noise and from 17.1% to 4.2% in
  electrode motion.
- **Electrode motion at -6 dB still fails:** 12.3% silent errors, nearly all undetected beats.
- The gate does not recover beats. It hands the stretch to a human, so in heavy noise PulseDefer
  automates almost nothing (6.4% of detected beats in muscle noise at 0 dB).
- Down to 12 dB, silent errors stay at or below 0.15% for every noise type.
- Without added noise the gate changes almost nothing except in svdb-865.
- Wrong automated labels never exceed 0.15% of beats.

## Locked test protocol

Written before DS2 was run. `manifests/frozen.json` holds every setting and a SHA-256 of each
model file; the git tag `ds2-freeze` marks the code. `evaluation/final.py` refuses to run on DS2
if anything differs, and refuses to run twice. It reports, for all 22 patients:

- the network and the baseline: macro-F1, sensitivity, precision and F recall, with patient intervals
- the policy in use, plus the same policy without the gate, without the 120 bpm rule, and with no
  deferral
- detector misses by class, and results for every patient

Nothing is tuned after this run, whatever it shows.

## Locked test results: DS2

Run once, on commit `ds2-freeze`, on 22 patients whose signals were never used for training or
tuning. Their published beat counts were known from the plan review and informed the class choice
(F merged into V, Q dropped). Raw output: `reports/final_ds2.json`. Brackets are 95% patient-bootstrap intervals.

| Model | Macro-F1 | S found | S precision | V found | V precision | F called V |
|---|---|---|---|---|---|---|
| **Network (in use)** | 0.723 (0.666-0.788) | 35% (23-86) | 22% (6-50) | 92% (80-99) | 96% (88-99) | 45% |
| Baseline | 0.685 (0.624-0.780) | 18% (5-75) | 19% (6-40) | 88% (73-97) | 93% (80-98) | 33% |

| Policy | Deferred | Silent errors | N | S | V |
|---|---|---|---|---|---|
| **In use** | 23.0% (15.5-30.9) | 1.77% (0.09-4.89) | 0.14% (0.02-0.36) | 38.9% (0.5-48.7) | 2.8% (0.1-8.7) |
| Without the gate | 23.0% (15.4-30.9) | 1.78% (0.10-4.90) | 0.15% (0.02-0.37) | 38.9% (0.5-48.7) | 2.8% (0.1-8.7) |
| Without the 120 bpm rule | 22.9% (15.4-30.7) | 1.77% (0.09-4.89) | 0.14% (0.02-0.36) | 38.9% (0.5-48.7) | 2.8% (0.1-8.7) |
| No deferral | 0.0% (0.0-0.0) | 7.45% (2.99-13.35) | 5.01% (1.72-9.41) | 65.4% (14.0-76.6) | 7.8% (1.2-20.3) |

**The safety claim did not hold for S beats.** 38.9% of S beats were silent errors, against 0.4% on
validation. Overall silent errors were 1.77%, against 0.08%.

- **Record 232 causes 708 of the 878 silent errors.** It holds 75% of DS2's S beats, mostly in long
  runs at about 82 bpm. They look like the patient's normal rhythm, the network calls them N with
  a median confidence of 0.999, and the 120 bpm rule cannot fire. This is the svdb-865 weakness
  at a normal heart rate: S found in runs is 9%, against 82% elsewhere.
- **Record 213 causes 95 more,** nearly all fusion (F) beats automated as N. Merging F into V made
  these count as missed V beats.
- Leaving out record 232, chosen after seeing the result and so not a headline, silent errors are
  0.36% overall and 1.1% for S. The large S interval shows how much one patient decides.
- **V beats held up:** 92% found at 96% precision, and no patient with 10 or more V beats was
  below half.
- The network's gain over the baseline is not settled (-0.027 to 0.088).
- Deferral cut silent errors from 7.4% to 1.8%. **The gate and the 120 bpm rule changed almost
  nothing here.** DS2 is mostly clean, so it does not test the gate.
- The detector found 99.95% of beats. There were no false automated S or V alarms.

Nothing was changed after this run. Any fix must be judged on data other than DS2.

## External test protocol: INCART

Written before INCART was run (tag `incart-freeze`). 75 recordings from 32 patients, lead II,
resampled from 257 Hz. Same settings, models and report as DS2; the script checks that the signal,
model and policy code is identical to `ds2-freeze`. The S-beat weakness found on DS2 is not fixed.

- Each recording runs as its own stream. Recordings of one person are joined before intervals
  are computed.
- Supraventricular escape beats (`n`, 32 beats) count as N, like the other escape beats.
- Before the run, only file checksums, lead names, lengths, label counts and label timing were checked.

## External test results: INCART

Run once, on commit `incart-freeze`: 75 recordings, 32 patients, other hospital and equipment. Raw
output: `reports/final_incart.json`. Brackets are 95% patient-bootstrap intervals.

| Model | Macro-F1 | S found | S precision | V found | V precision | F called V |
|---|---|---|---|---|---|---|
| **Network (in use)** | 0.799 (0.665-0.876) | 97% (88-98) | 34% (7-58) | 88% (78-96) | 93% (87-98) | 67% |
| Baseline | 0.812 (0.647-0.903) | 85% (28-95) | 40% (3-69) | 87% (77-94) | 95% (90-98) | 45% |

| Policy | Deferred | Silent errors | N | S | V |
|---|---|---|---|---|---|
| **In use** | 33.3% (25.3-41.6) | 0.36% (0.06-0.88) | 0.10% (0.02-0.25) | 0.6% (0.0-1.0) | 2.3% (0.1-7.3) |
| Without the gate | 29.0% (21.9-36.6) | 0.40% (0.09-0.93) | 0.16% (0.04-0.33) | 0.6% (0.0-1.0) | 2.3% (0.1-7.3) |
| Without the 120 bpm rule | 30.2% (23.3-37.6) | 0.37% (0.07-0.89) | 0.10% (0.02-0.25) | 0.6% (0.0-1.0) | 2.4% (0.2-7.4) |
| No deferral | 0.0% (0.0-0.0) | 3.39% (1.97-5.12) | 2.30% (1.17-3.95) | 3.0% (1.8-12.0) | 11.8% (4.5-21.9) |

- **Safety mostly held:** 0.36% silent errors, and 0.6% for S beats against 38.9% on DS2. Only
  24 INCART S beats fall in runs of 10 or more (474 on DS2, 424 of them under 100 bpm), so INCART
  hardly tests the DS2 weakness and does not show that it is gone.
- **It asks for help too often:** 33.3% deferred against a 20% target. The gate adds 4.3 points
  and lowers silent errors only from 0.40% to 0.36%. It marks 36% to 41% of the time unreadable for
  patients 2, 5 and 18.
- **The network does not beat the baseline here:** macro-F1 0.799 against 0.812 (gain -0.068 to
  0.058). It finds more S beats, 86% against 47% inside runs, but with more false S calls.
- **Patient 27 causes 372 of the 626 silent errors:** 366 V beats automated as N. Only 31% of their V beats
  were recognised. Patients 2 and 8 were also below half, but their V beats were mostly deferred.
- **S precision is 34%.** Most false S calls (over 99% of those on N beats) go to a human.
- The detector found 99.81% of beats; 90 V beats were missed, 61 of them in patient 10.

### Both locked tests

| | DS2 (22 patients) | INCART (32 patients) |
|---|---|---|
| Macro-F1, network / baseline | 0.723 / 0.685 | 0.799 / 0.812 |
| Deferred | 23.0% | 33.3% |
| Silent errors, deferral off / on | 7.45% / 1.77% | 3.39% / 0.36% |
| S silent errors | 38.9% | 0.6% |
| V silent errors | 2.8% | 2.3% |

On both sets, deferral cut silent errors by a factor of 4 to 9, and what remained came mostly from
one patient. The network's advantage over the baseline is not established on either.

## Phase 6 live service

`python -m pulsedefer.serving.api` accepts raw 360 Hz single-lead ECG over a WebSocket and returns
one event per beat: automated, or deferred with the reasons. It also reports when the signal becomes
unreadable, even if no beat is found, because noise can hide beats.

- **Same system as the locked tests.** The signal, network and policy code is unchanged since
  `ds2-freeze`. A test compares the service's settings and model fingerprints with `frozen.json`.
- **Model file:** the three networks are exported as one 4.2 MB ONNX file that runs without PyTorch.
  Debug data written by the exporter is removed, because it held local folder names.
- **Starting up:** beats in the first 3 seconds go to a human and do not reach the network. The
  locked tests did not score those seconds.
- **Limits:** 360 Hz input only, one patient per connection, at most 8 connections, 10 seconds per
  message, and no login. It listens only on the local machine unless told otherwise.
- **Dropped:** the class activation map. The network combines shape with timing and memory after
  pooling, so a plain map would not show why it decided.

### Compared with the offline evaluation (9 validation patients)

| Check | Result |
|---|---|
| Largest logit difference, PyTorch against ONNX, same beats | 0.000008 (limit 0.0001) |
| Beats found | 22,791 in both |
| Automate or defer decisions that differ | 10 |
| Deferred, live / offline | 23.31% / 23.30% |
| Silent errors, live / offline | 0.08% / 0.08% |
| R peak to decision, 95th percentile | 596 ms (limit 750 ms) |
| Work per 100 ms of signal, median / 99th percentile | 0.36 / 2.06 ms |

The 10 different decisions come from 9 beats that the annotators could not classify. The offline
evaluation drops them, but a live service cannot know to. When the service was made to skip them too,
every decision matched. The locked tests dropped such beats in the same way.

The exported file was compared on the same processor. Offline results come from the graphics card,
which adds probability differences of about 0.0002.

### One-hour soak test

Real-time streams from 8 validation patients at once over real connections for 60 minutes. Shorter
recordings were repeated. Client and server ran on the same laptop, so network delay is not included.

| Check | Result |
|---|---|
| Beats answered | 38,637 |
| Connections matching a direct replay exactly | 8 of 8 |
| Server errors / sessions left open | 0 / 0 |
| R peak to decision, median / 95th / 99th percentile / longest | 560 / 605 / 613 / 2370 ms |
| Server memory after warm-up / at the end | 159.5 / 159.0 MB |

The longest delays are start-up beats, which wait for the detector to finish its first 3 seconds.

### Automatic checks

On every push, GitHub runs the style checks and every test that needs no recordings, then builds the
container, starts it and streams a made-up signal through it. Tests on real recordings are skipped
there and run only on the development laptop.

## Phase 7 demo page

The service also serves one page, with no extra packages, that plays a stored recording into
`/stream` in real time and draws each decision. The page holds the expert labels and marks silent
errors; the service never receives them.

- **Clips:** four 90-second examples, chosen by hand, so they illustrate behaviour and do not measure
  it. Three come from validation patients. The fourth, record 232 from DS2, shows the known failure
  and was added after the locked test. No automatic check judges the system on it.
- **Noise:** the NSTDB test halves, mixed in the page with the same gain formula as the stress test.
- **Known mistake on show:** the very fast clip is clean, but the quality gate calls it unreadable.
- **Checked in a browser:** the failure clip gave 77 automated, 13 deferred and 61 silent errors, the
  same as running the engine directly.
- **Published numbers:** a test compares the README and the page with the locked reports.

The README video (`docs/demo.mp4`) is a real-time recording of this page running against the live
service. The narration is an AI voice (Kokoro, Apache 2.0) made offline, and the video says so.

## Laptop profile

Measured: i7-14650HX (16 cores), 24 GB RAM, RTX 5060 Laptop 8 GB, 720 GB free, Windows 11.

| Setting | Choice | Reason |
|---|---|---|
| PyTorch | CUDA build that supports the RTX 50 series, in a project venv | The global install is CPU-only |
| Data location | `%USERPROFILE%\pulsedefer-data`, overridable with `PULSEDEFER_DATA` | Keeps datasets out of OneDrive sync |
| venv, `node_modules` | Also outside OneDrive | Avoids file locks and slow sync |
| Model size | Under 1M parameters | Fits easily in 8 GB and serves on CPU |
| Training | Mixed precision, starting batch size 512, reduced if memory is short | 8 GB VRAM limit |
| Data loading | Arrays in memory, `num_workers=0` | Windows worker processes start slowly and copy memory |
| Preprocessing | Record by record, at most 8 processes | Leaves RAM and cores for other apps |
| Serving | ONNX Runtime on CPU | The demo must run on machines without a GPU |
| Docker | Only for final packaging | Docker Desktop takes a noticeable share of 24 GB RAM |

Benchmark while plugged in; laptop power limits change latency results.

## Phases

| Phase | Weeks | Deliverables | Done when | Main risk |
|---|---|---|---|---|
| 1 Data and splits | 1 | `data/{download,labels,splits}.py`, manifests, class count report | No subject overlap; counts match PhysioNet; at least 9 calibration patients each with S and V beats | Silent data errors: record 114 has reversed signals, SVDB publishes no subject IDs |
| 2 Causal signal pipeline | 2-3 | `signal/{filters,rpeak,features,stream}.py` | Stream and batch match within 1e-6; R-peak sensitivity and precision above 99% on clean development records | Training on annotated peaks, serving detected ones |
| 3 Baseline and model | 3-5 | `models/{baseline,resnet1d,train}.py`, `evaluation/metrics.py` | CNN beats baseline on validation macro-F1 over 3 seeds, or the reason is documented | Chasing results from beat-level splits |
| 4 Conformal deferral | 5-6 | `conformal/{lac,hierarchical,policy}.py`, risk-coverage curves, softmax-threshold comparison | Synthetic coverage tests pass; about 90% per-class coverage over 100+ patient resplits | Coverage reached by deferring everything |
| 5 Stress and final evaluation | 6-7 | `noise/nstdb.py`, `signal/quality.py`, `evaluation/final.py`, `reports/final_{ds2,incart}.json` | Config frozen, DS2 and INCART run once, failures published | Tuning after seeing DS2 |
| 6 Serving and CI | 7-8 | `serving/{export,engine,api}.py`, `evaluation/serving.py`, Dockerfile, CI | PyTorch/ONNX logits within 1e-4; p95 R-peak-to-decision under 750 ms; one-hour soak test | Training/serving drift |
| 7 UI and release | 9-10 | `serving/static/`, `evaluation/demo.py`, `README.md`, `MODEL_CARD.md`, public demo, video | A stranger understands it in 30 seconds | Spending weeks on polish |

If time runs short, cut UI features first. Never cut Phases 4 or 5.
CI gates use validation data only, never DS2 or INCART.
