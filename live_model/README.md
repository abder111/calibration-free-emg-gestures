# Aura live test — model of team Abderrahman Es-safi

`predict(window) -> gesture` for one 1.4 s window. Runs on a laptop CPU, with no internet, no retraining, no warm-up and no calibration. Each window is classified on its own.

## Run

```bash
pip install -r requirements.txt
```

```python
from predict import predict
gesture = predict(window)   # 'rest' | 'fist' | 'open' | 'point' | 'pinch' | 'thumb-up'
```

`window` can be either of:
* a pandas DataFrame in the v2 test format, with columns `ch1..ch8` and, if available, `ax ay az gx gy gz imu_new`. Other columns such as `t` and `action_id` are ignored.
* a numpy array `(n, 8)` (EMG) or `(n, 14)` (EMG then ax, ay, az, gx, gy, gz).

Sampling rate and units must match the v2 test files (about 250 Hz, 1.4 s window). Channels are mean-centred inside `predict`, so passing already-centred data is fine.

**Input channels:**
* the 8 EMG channels are required;
* the 6 IMU channels are optional. If they are present, the EMG+IMU model is used (more accurate); otherwise the EMG-only model;
* roll, pitch and yaw are not used.

Check on the v2 test files, one window at a time:

```bash
python run_test_windows.py --data /path/to/competition_data   # writes predictions_live.csv, prints ms per window
```

Measured on our side: about 60 ms per window on a laptop-class CPU.

## Model

* **Per-window features:**
  * EMG cross-spectral covariances in 5 bands;
  * robust covariances of band-passed EMG;
  * 160 hand-crafted EMG and IMU features.
* **Tangent-space mapping:** covariances are mapped to the tangent space at a fixed reference learned from the training data.
* **Classifier:** ExtraTrees with 300 trees, trained on all v2 training sessions except train_23.
* **Model file:** `model/aura_live_model.joblib`, which holds both variants.

**Expected accuracy on new users** (leave-one-person-out cross-validation, macro-F1):
* EMG + IMU: **0.389**
* EMG only: **0.325**

See `SOLUTION_REPORT.md` for the full method, our leaderboard results (private 0.802 for the batch version S4), and what we tested.

## Reproduce the model

```bash
python train.py --data /path/to/competition_data --cv   # about 5 min for features + training; --cv adds the person-out CV
```

## Files

| File | Content |
|---|---|
| `predict.py` | Inference API `predict(window)`, `predict_proba(window)` |
| `aura_features.py` | Per-window feature extraction (self-contained) |
| `model/aura_live_model.joblib` | Trained weights (EMG+IMU and EMG-only) |
| `train.py`, `training/` | Rebuild the model from the competition data |
| `run_test_windows.py` | Window-by-window check on the v2 test files |
| `requirements.txt` | Library versions |
| `SOLUTION_REPORT.md` | Method, results and lessons |

No external data or pretrained models are used.
