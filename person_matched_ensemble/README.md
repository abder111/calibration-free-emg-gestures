# Aura calibration-free EMG: person-matched, drift-aware HLDA ensemble (rule-compliant version)

Every test window is labelled by the argmax of its own class probabilities. Nothing at inference uses protocol
class counts or proportions: no assignment, no rebalancing, no protocol priors, no post-processing of label counts.
The only batch step is the one the host allows with disclosure: per-file statistics of the unlabeled test inputs
(normalisation reference and person matching). A single-window mode (`live.py`) is included for the live check.

```bash
export PROJECT=/path/to/vr-calibration-free-emg-challenge-pieeg   # train/, test/, sample_submission.csv
python build_features.py        # windows + features                       (~90 s on 2 CPU cores)
python model.py cv              # leave-one-session-out CV, argmax          (~2 min)
python model.py submit sub_S4_compliant_mine_only_faradapt
                                # -> outputs/claude/<name>.csv              (~1 min)
python model.py submit sub_S5_compliant_mine_weighted --weights hk=0.5,lr_m=0.5,svm_m=1,et=1.5
                                # same as S4 with re-weighted views
python model.py submit sub_S3_compliant_mine_plus_v7_faradapt --extra cache/final_submission_v7_v5_plus_hybrid.npz
                                # same, geometric-mean blended (weight 1 of 5) with the v7 pipeline's per-window
                                # probabilities (src/28_matched_final.py: raw model outputs, before its assignment step)
python live.py train            # single-window model -> claude_cache/live_model.pkl
python live.py submit sub_live  # feeds the test windows ONE AT A TIME through the live model
```

If `cache/train/*.parquet` (your converted files) exist they are read instead of the `.xlsx` (same content).
Dependencies: numpy, scipy, pandas, pyarrow, scikit-learn. `python-calamine` is optional, for fast xlsx reading.
No external data, no pretrained models, no GPU.

## Method

1. **Windows in the test format.** Each guided segment is cut into 1.4 s windows and every channel is mean-centred.
   Test windows are centre crops. Training adds augmentation crops: ±0.8 s for gestures, ±0.08 s for rests.
   Features use the first 400 rows at most. Window length and row count are never used as features.
2. **Features (per window):**
   * Cross-spectral covariances in 5 bands (4–18, 20–46, 74–96, 104–116 Hz, plus an EMG broadband with the mains
     bins left out).
   * Robust (Huber M-estimator) covariances of band-passed, notched and differenced EMG. These down-weight the
     transient bursts that come with packet loss.
   * Hand-crafted EMG time-domain, spectral and envelope features, and IMU motion features (new IMU samples only).
3. **Per-file normalisation (unsupervised, per recording / test file).** Each covariance is mapped to tangent space
   at its own file's log-Euclidean mean. Hand-crafted features are z-scored per file. For a *far* target (nearest
   training session at energy distance > 4.5; on the test set only test_2), the tangent vectors are also divided by
   the file's RMS tangent norm per band.
4. **Person matching (no labels).** Energy distance between the target's windows and each train session, in a
   fixed-reference tangent space. Keep sessions within 5 of the nearest, then cut at the largest gap ≥ 2.
5. **Models.** Four views, geometric-mean blend, then argmax per window:
   * **HLDA**: class means from the matched sessions. The within-class covariance is pooled over all sessions (50%)
     and the matched sessions (50%), with shrinkage 0.3. Rest is modelled as 5 sub-classes, one per gesture block,
     to follow the slow EMG drift within a session; they are merged back at prediction. Equal class priors.
   * Logistic regression and RBF-SVM on the matched sessions.
   * ExtraTrees (400 trees × 3 seeds, 10 classes including the rest sub-classes) on the matched sessions.
   * Optional fifth view (`--extra`): the v7 pipeline's per-window probabilities, weight 1.

## Cross-validation (leave one session out, argmax per window, no count constraint)

| Pipeline | Global macro-F1 | Mean per recording | Near targets | Far targets |
|---|---|---|---|---|
| 4 own views (S2) | 0.789 | 0.768 | 0.839 | 0.505 |
| 4 own views + far-target dispersion normalisation (**S4**) | **0.797** | 0.778 | 0.839 | 0.551 |
| S4 with views re-weighted (HLDA 0.5, LR 0.5, SVM 1, ExtraTrees 1.5) (**S5**) | 0.807* | 0.787* | | |
| S2 + v7 (S1) | 0.799 | 0.778 | 0.842 | 0.541 |
| S4 + v7 (**S3**) | **0.807** | 0.784 | 0.842 | 0.569 |
| Single-window live mode (`live.py`) | 0.692 | 0.670 | 0.759 | 0.345 |

\*S5's weights were chosen on this same CV, so 0.807 is optimistic. Choosing weights on half of the sessions and
scoring on the other half gives a real gain of about +0.007 over equal weights, so expect about 0.804.
Public leaderboard: S4 0.755, S3 0.735 (about 98 scored windows, so ±0.02 is 2 windows).

"Far" means the 6 sessions with no training session closer than 4.5 (5, 8, 9, 13, 14, 16). `python model.py cv` runs
the S4 row with 1 ExtraTrees seed; the rows with v7 use your v7 out-of-fold probabilities (`cache/cv_v7.npz`).
Per class (S3): rest 0.89, fist 0.86, open 0.85, point 0.84, pinch 0.60, thumb-up 0.80. The main error is
pinch ↔ rest. Pinch produces very little forearm EMG on this armband, less than the average rest window.

**Ceiling check.** A classifier trained on labelled windows of the *same* recording (5-fold by segment) reaches
only 0.84–0.85 macro-F1, with pinch F1 0.64. The cross-person pipeline is already at that level on near targets
(0.842), so the remaining gap is mostly far targets and the pinch/rest overlap in the signal itself.

Ideas that did not help in this CV and are not used: removal of anomalous spatial directions for far targets (it
pulls test_2 close to its person's sessions, but it hurt in CV and on synthetic corruption), CORAL alignment
(+0.02 on far sessions only, not robust), mixing-invariant eigenvalue features, finer spectra and coherence features,
finer rest sub-classes, class-specific covariances, unsupervised EM adaptation of class means with fixed
priors, per-file kNN label spreading, per-file cluster-then-label, stacking the views, all-session ExtraTrees,
shape-only (trace-normalised) covariances, extra temporal-envelope features, armband-rotation search (test_2 is not
a channel rotation of any train session) and stronger covariance shrinkage.

## Rule disclosures

**Per-file statistics of the unlabeled test inputs, used at inference (allowed with disclosure):**
* the per-file tangent-space reference (log-Euclidean mean), per-file z-scoring and, for far files, per-file
  dispersion normalisation;
* person matching: energy distance between a test file's windows and each train session;
* the far rule, which uses the same distance.

test_3 is treated as one file. The v7 view also uses per-file z-scoring and person matching
(`src/28_matched_final.py`, `src/36_general.py`) and takes its probabilities *before* its own assignment step.

**Not used:** labels or IDs of test windows; protocol class counts or proportions in any form; v1 test data or any
v1↔v2 mapping; the train_23/test_3 overlap (no row of test_3 is identified or treated differently; train_23 is used
like every other train session); window length, row count, timestamps or row order as features or cues;
external data.

**Live / single-window operation:** `live.py` classifies each 1.4 s window on its own. It uses no per-file
statistic, no warm-up or calibration and no matching. The tangent reference is fixed (the training mean, stored in
the model file) and the model is a general ExtraTrees trained on all 28 sessions. API:
`LiveModel.load().predict_window(emg, imu, imu_new)`. Its CV (0.692) is lower because it cannot adapt to the person.

## Files

* `common.py`: data access, segments, SPD geometry, per-file normalisation.
* `build_features.py`: windows and features.
* `model.py`: matching, HLDA, LR, SVM, ExtraTrees, blend, CV and submission (batch mode).
* `live.py`: single-window mode.
* `cv_log.txt`: output of `python model.py cv`.

Note: the v7 pipeline (`src/28_matched_final.py`, `src/36_general.py`) is not part of this repository, so only the S4 and S5 recipes can be rerun here.

The earlier submissions in `outputs/claude/` (sub_A … sub_K) used a per-file assignment to the protocol counts.
The host has since ruled that out, so they must not be selected as final submissions.
