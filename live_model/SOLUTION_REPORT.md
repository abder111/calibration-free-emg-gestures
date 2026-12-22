# Aura: Calibration-Free EMG Challenge — solution report

Team: Abderrahman Es-safi

## 1. Summary

Our best rule-compliant method on the Kaggle test set is a **person-matched ensemble on Riemannian covariance features** (submission S4). It has a **private-leaderboard macro-F1 of 0.802**, the highest of our rule-compliant submissions. For the live test we deliver its **single-window version**. It reuses the same per-window features, classifies each 1.4 s window on its own and needs no calibration.

## 2. Leaderboard method (S4 family)

Per window, computed from that window only:
* cross-spectral EMG covariances in 5 bands (4–18, 20–46, 74–96, 104–116 Hz and a broadband without the mains bins);
* robust (Huber M-estimator) covariances of band-passed, notched and differenced EMG, which down-weight packet-loss bursts;
* 160 hand-crafted features: Hjorth parameters, zero crossings, waveform length, MAV, skewness, kurtosis, spectral centroid and median frequency, envelope shape, and IMU motion statistics.

Per test file, unsupervised (Category 2, disclosed):
* covariances are mapped to the tangent space at the file's own mean, and hand-crafted features are z-scored per file;
* the file is matched to the most similar training sessions with an energy distance (no labels).

Models: hierarchical LDA (rest modelled as 5 drift sub-classes, equal class priors), logistic regression, RBF-SVM and ExtraTrees, combined by a weighted geometric mean. Each window is labelled by the argmax of its own probabilities. No class counts, proportions, priors from the protocol, IDs, order, timestamps or window length are used.

Cross-validation (leave one session out): macro-F1 ≈ 0.80.

## 3. Results

| Submission | Method | Public | Private |
|---|---|---|---|
| **S4** | person-matched HLDA + LR + SVM + ExtraTrees | 0.755 | **0.802** |
| S5 | S4 with re-weighted views | 0.755 | 0.801 |
| S3 | S4 + our earlier v7 pipeline | 0.735 | 0.800 |
| TabICL variants (selected as Kaggle finals) | public-LB-tuned ensembles with a TabICLv2 view | 0.840–0.863 | 0.744–0.779 |

The public leaderboard covers only about 98 windows. Variants tuned on it gained publicly and lost privately. S4 was tuned only on cross-validation and generalised best. We regard S4 as our real method, even though the two Kaggle finals we selected were TabICL variants.

Submissions that forced each file to the protocol's class counts were built early in the competition. After the host's clarification they were withdrawn from final selection and are not part of this solution.

## 4. Live model (delivered)

The live setting has new users and one window at a time, with no file statistics. Person matching and per-file normalisation are therefore impossible. The delivered model keeps the S4 per-window features. Covariances are mapped to the tangent space at a **fixed reference learned from the training data**, and a general ExtraTrees classifier (300 trees) is trained on all training sessions except train_23. There are two variants:
* EMG + IMU, used when the accelerometer and gyroscope columns are present;
* EMG only, used when only ch1..ch8 are given.

Honest expected performance, from leave-one-**person**-out CV (every window of the held-out person unseen):

| Variant | Macro-F1 |
|---|---|
| EMG + IMU | 0.389 |
| EMG only | 0.325 |

Alternatives tested in the same new-person CV, none better than ExtraTrees alone:
* gain-normalised covariances (EMG only 0.304, EMG + IMU 0.374);
* logistic regression 0.278, shrinkage LDA 0.283, gradient boosting 0.375, class-balanced ExtraTrees 0.374;
* blends of these models (at most 0.391).

The gap between leave-session-out (≈ 0.69 for this model) and leave-person-out shows that new users are the real difficulty. The IMU adds about 0.08.

## 5. What limits accuracy

* **Pinch vs rest.** On this armband, pinch produces almost no forearm EMG. Even a classifier trained on labelled windows of the same recording reaches only about 0.85 macro-F1, with pinch at 0.64.
* **Electrode placement and gain differ strongly between people and sessions.** For recordings unlike any training session, accuracy drops sharply.

## 6. Data and rules

Only the competition's v2 data. No external data or pretrained models in the live model. No test labels, v1 data, train/test overlap, IDs, row order or window length as predictors.
