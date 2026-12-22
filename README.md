# Hand gestures from muscle signals, without calibration

My solution to the [Aura: Calibration-Free EMG Challenge](https://www.kaggle.com/competitions/vr-calibration-free-emg-challenge-pieeg) (PiEEG, on Kaggle, 28 October to 1 December 2026).

**In one line:** recognise six hand gestures from an 8-channel armband on people the model has never seen, with Riemannian covariance features and an ensemble that finds the most similar training recordings by itself.

| | |
|---|---|
| Task | 6 classes: rest, fist, open, point, pinch, thumb-up |
| Input | 1.4 s windows, 8 EMG channels at about 250 Hz + accelerometer and gyroscope |
| Metric | Macro-F1 |
| Best rule-compliant score | **0.802 private**, 0.755 public (submission S4) |
| Selected final submissions | TabICL variants, 0.744 to 0.779 private |
| Stack | Python, NumPy, SciPy, scikit-learn, PyTorch, TabICL |

## The problem

The same gesture gives different signals on two people, and even on one person when the armband moves. Most systems ask each user for a calibration session. Here the goal is to put the armband on and have it work.

## Pipeline

```mermaid
flowchart TD
    A[EMG + IMU window, 1.4 s] --> B[Cross-spectral covariances<br/>5 frequency bands]
    A --> C[Robust covariances<br/>resist packet-loss bursts]
    A --> D[160 time, spectral<br/>and motion features]
    B --> E[Tangent space of the<br/>recording's own mean]
    C --> E
    D --> F[Z-score per recording]
    E --> G[Person matching<br/>energy distance to each training session, no labels]
    F --> G
    G --> H1[Hierarchical LDA]
    G --> H2[Logistic regression]
    G --> H3[RBF-SVM]
    G --> H4[ExtraTrees]
    H1 --> I[Weighted geometric mean]
    H2 --> I
    H3 --> I
    H4 --> I
    I --> J[Most likely gesture, window by window]
```

1. **Riemannian features.** A covariance matrix describes how the muscles work together. Working in the tangent space at the recording's own mean removes much of the shift between people.
2. **Person matching without labels.** An energy distance compares the new recording with each training session, and only the closest sessions train the classifiers.
3. **Rest that drifts.** Muscle tone changes slowly, so rest is modelled as five sub-classes, merged at prediction.

## Results

| Submission | Method | Public | Private |
|---|---|---|---|
| **S4** | person-matched ensemble | 0.755 | **0.802** |
| S5 | S4 with re-weighted models | 0.755 | 0.801 |
| S3 | S4 + an earlier pipeline | 0.735 | 0.800 |
| TabICL variants (my selected finals) | ensembles tuned with the public score in view | 0.840 to 0.863 | 0.744 to 0.779 |

**The lesson I keep from this competition:** the public leaderboard scored only about 98 windows. The variants that climbed there lost on the private set, while S4, chosen by cross-validation, held. I selected the wrong files. Next time I trust the cross-validation.

Early submissions that forced each file to the expected number of gestures scored higher publicly. The host ruled them out, so they are not part of this solution.

## Batch and live versions

The host also tests models live: a new user, one window at a time, no statistics on the rest of the recording. Person matching is then impossible, so `live_model/` uses a fixed reference and one ExtraTrees model.

| Evaluation | Macro-F1 |
|---|---|
| Batch version, leave one session out | about 0.80 |
| Live version, leave one session out | about 0.69 |
| Live version, leave one **person** out, EMG + IMU | 0.389 |
| Live version, leave one **person** out, EMG only | 0.325 |

The last two lines are the honest estimate for a new user. Truly calibration-free recognition is still open with this data.

## What limits accuracy

- **Pinch looks like rest.** It produces almost no forearm signal on this armband. Even a classifier trained on the same recording reaches about 0.85 overall, and 0.64 on pinch.
- **Placement and gain vary a lot** between sessions.

## Run

Put the competition's `train/`, `test/` and `sample_submission.csv` in the repository root.

```bash
pip install -r person_matched_ensemble/requirements.txt
export PROJECT=$PWD
cd person_matched_ensemble
python build_features.py                 # about 90 s on 2 CPU cores
python model.py cv                       # leave-one-session-out validation
python model.py submit S4                # writes the submission
```

```bash
cd live_model
python train.py --data .. --cv           # rebuilds model/aura_live_model.joblib (48 MB, not stored here)
python run_test_windows.py --data ..     # one window at a time
```

## Repository

| Path | Content |
|---|---|
| `person_matched_ensemble/` | the 0.802 solution, with a detailed README |
| `live_model/` | single-window version: `predict(window) -> gesture`, and its report |
| `tabicl_experiments/` | spatial filters, motion models, TabICLv2 views and ensembles |

No competition data and no trained weights are included. An AI coding assistant (Claude) was used during development, which is why some cache folders carry its name.
