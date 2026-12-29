# Model card: PulseDefer

## What it is

Three small neural networks (348,163 parameters each) whose probabilities are averaged, plus fixed
rules that decide when to ask a human. File: `src/pulsedefer/serving/pulsedefer.onnx`.

- **Input:** one ECG lead at 360 Hz.
- **Output for each beat:** N (ordinary), S (starts in the upper heart) or V (starts in the lower
  heart), or "ask a human" with the reasons.

## Intended use

Research, teaching and showing how a model can hand uncertain cases to a person.

**Do not use it** for diagnosis, treatment, patient monitoring or alarms. It has not been clinically
validated or approved by any regulator.

## Training data

| Step | Patients | Source |
|---|---|---|
| Learning | 60 | MIT-BIH DS1 and SVDB |
| Checking progress | 9 | same |
| Setting the "sure enough" level | 30 | same |

Nobody appears in two groups. SVDB does not publish patient identities, so each of its recordings is
assumed to be a different person.

## Test results

DS2 (22 patients) and INCART (32 patients) were each run once with frozen settings. Brackets are 95%
ranges from resampling patients.

| | DS2 | INCART |
|---|---|---|
| Silent errors | 1.77% (0.09-4.89) | 0.36% (0.06-0.88) |
| Sent to a human | 23.0% (15.5-30.9) | 33.3% (25.3-41.6) |
| S beats found / precision | 35% / 22% | 97% / 34% |
| V beats found / precision | 92% / 96% | 88% / 93% |

"Found" and "precision" describe the networks before any beat is sent to a human.

## Known limits

- **It can be confidently wrong.** Long runs of S beats at a normal heart rate look like a normal
  rhythm to it. On DS2, 38.9% of S beats were silent errors.
- **One patient can dominate.** Most silent errors on each test came from a single person, so results
  for a new person could be much better or worse than the average.
- **Heavy electrode noise still hides beats.** At -6 dB, 12.3% of validation beats were silent errors.
- **Some fast rhythms are mistaken for noise** and sent to a human.
- **Fusion beats** (a blend of N and V) are counted as V and are often called N.
- **Not studied:** results by age, sex or ethnicity, children, pacemakers, and other leads or devices.
- **Confidence is not a guarantee.** The 99.167% level was set to send 20% of calibration beats to a
  human. It does not mean 99.167% of answers are right.

DS2's published beat counts were known before testing and informed the choice to merge fusion beats
into V. Its signals were not used for training or tuning.
