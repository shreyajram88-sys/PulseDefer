# PulseDefer

A live heartbeat classifier that knows when not to answer. It labels the beats it is sure about and
sends the rest to a human, with a reason.

[![The demo page, labelling some beats and sending others to a human](docs/demo.jpg)](docs/demo.mp4)

**[Watch the 2-minute video](docs/demo.mp4)**, which explains what is happening step by step. It has
captions, and the voice is AI-generated.

**Research demo, not a medical device.**

## Try it

There is no public website yet, so the demo runs on your own computer. To see it without installing
anything, [watch the video](docs/demo.mp4).

From the project folder, with Python 3.11 or newer:

```
pip install ".[serve]"
python -m pulsedefer.serving.api
```

Keep that window open and go to `http://127.0.0.1:8000` in your browser. The address means "this
computer", so it only works while PulseDefer is running. Choose a patient, watch it decide, and add
noise while it runs.

Or use Docker, then open the same address:

```
docker build -t pulsedefer .
docker run -p 127.0.0.1:8000:8000 pulsedefer
```

## What you will see

**A steady heart.** Each tall spike is one heartbeat. A blue **N** means PulseDefer is sure the beat is
ordinary. The first 3 seconds always go to a human while it warms up.

![Eight evenly spaced beats, each labelled N](docs/steady.png)

**A noisy signal.** Here a moving electrode disturbs the recording. The grey background means the signal
is unreadable, so every beat there goes to a human. It takes several seconds to notice, and a mistake
can slip through before that.

![A distorted signal on a grey background, with every beat marked by a question mark](docs/noise.png)

**The known failure.** These are S beats, which start in the upper part of the heart. They come at a
normal pace, so PulseDefer calls them ordinary and warns nobody. Each red cross is a wrong label. In
this 90-second clip that is 61 of 91 beats.

![A row of beats marked with red crosses, labelled N when experts say S](docs/failure.png)

## Results

Two test sets were locked away and each was run once, after every setting was frozen. Nothing was
changed afterwards. A **silent error** is a beat that was labelled wrongly, or missed, with no warning.

| | DS2 (22 patients) | INCART (32 patients) |
|---|---|---|
| Silent errors, if it never asked a human | 7.45% | 3.39% |
| **Silent errors, as used** | **1.77%** | **0.36%** |
| Beats sent to a human | 23.0% | 33.3% |
| Silent errors among S beats | 38.9% | 0.6% |
| Silent errors among V beats | 2.8% | 2.3% |
| Macro-F1, network / simple baseline | 0.723 / 0.685 | 0.799 / 0.812 |

### What does not work

- **Long runs of S beats at a normal heart rate are called normal, with high confidence.** One DS2
  patient caused 708 of the 878 silent errors. The demo includes this patient as "Known failure".
- **The network is not proven better than the simple baseline.** The difference could be chance on
  both tests.
- **It asks for help more often than the 20% target,** especially on INCART.

## How it works

1. **Clean:** filter the signal using only past samples, and find each heartbeat.
2. **Check:** decide once a second whether the signal is readable at all.
3. **Classify:** three small networks look at the beat's shape, its timing and earlier beats.
4. **Decide:** label the beat only if the signal is readable, the networks are at least 99.167% sure,
   and it is not calling a sustained rhythm above 120 bpm normal. Otherwise ask a human.

A decision takes about 0.6 seconds, mostly spent waiting for the beat to finish.

## Learn more

- [SPEC.md](SPEC.md): every decision, result and mistake along the way
- [MODEL_CARD.md](MODEL_CARD.md): what the model is for, how it was tested and its limits
- `python -m pulsedefer.serving.api --help`, and the top of `serving/api.py` for the message format

## Run the tests

```
pip install -e ".[serve,research,dev]"
pytest
```

Tests that need the heart recordings are skipped unless you download them with
`python -m pulsedefer.data.download`.

## Data

Trained and tested on public PhysioNet databases. The demo clips contain information from the
[MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/), the
[MIT-BIH Supraventricular Arrhythmia Database](https://physionet.org/content/svdb/1.0.0/) and the
[MIT-BIH Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/), made available
under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/). The clips were
shortened and resampled, and stay under that license.
