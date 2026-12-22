"""Aura live model: predict(window) -> gesture.

Each 1.4 s window is classified on its own: no warm-up, no calibration, no statistics from other windows,
no internet. Works on CPU with numpy / scipy / pandas / scikit-learn.

    from predict import predict
    gesture = predict(window)          # 'rest' | 'fist' | 'open' | 'point' | 'pinch' | 'thumb-up'

`window` can be
  * a pandas DataFrame in the v2 test format: columns ch1..ch8, optionally ax ay az gx gy gz and imu_new
    (any other columns, e.g. t or action_id, are ignored);
  * a numpy array (n, 8) with the 8 EMG channels, or (n, 14) with EMG then ax ay az gx gy gz.
If the IMU columns are present the EMG+IMU model is used, otherwise the EMG-only model.
"""
from pathlib import Path
import numpy as np
import joblib
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import aura_features as AF

CLASSES = ['rest', 'fist', 'open', 'point', 'pinch', 'thumb-up']
EMG_COLS = [f'ch{i}' for i in range(1, 9)]
IMU_COLS = ['ax', 'ay', 'az', 'gx', 'gy', 'gz']
_MODEL_PATH = Path(__file__).resolve().parent / 'model' / 'aura_live_model.joblib'
_MODEL = None


def _load():
    global _MODEL
    if _MODEL is None:
        _MODEL = joblib.load(_MODEL_PATH)
    return _MODEL


def _split(window):
    """-> emg (n,8), imu (n,6) or None, imu_new (n,) or None"""
    if hasattr(window, 'columns'):
        emg = window[EMG_COLS].to_numpy(np.float64)
        has_imu = all(c in window.columns for c in IMU_COLS)
        imu = window[IMU_COLS].to_numpy(np.float64) if has_imu else None
        inew = window['imu_new'].to_numpy() if (has_imu and 'imu_new' in window.columns) else None
        return emg, imu, inew
    a = np.asarray(window, np.float64)
    if a.ndim != 2 or a.shape[1] not in (8, 14):
        raise ValueError('window must be (n, 8) EMG or (n, 14) EMG+IMU, or a DataFrame with ch1..ch8')
    return a[:, :8], (a[:, 8:14] if a.shape[1] == 14 else None), None


def _features(emg, imu, inew, spec):
    emg = emg - emg.mean(0)                                    # mean-centred per channel, as in v2
    if imu is None:
        imu_ = np.zeros((len(emg), 6)); inew_ = np.ones(len(emg), np.int8)
    else:
        imu_ = imu - imu.mean(0)
        inew_ = np.ones(len(emg), np.int8) if inew is None else (np.asarray(inew) == 1).astype(np.int8)
        if inew_.sum() < 8:                                    # no imu_new information -> use every row
            inew_ = np.ones(len(emg), np.int8)
    covs, rob, f = AF.one(dict(emg=emg.astype(np.float32), imu=imu_.astype(np.float32), inew=inew_))
    x = np.c_[AF.tangent_fixed(covs[None].astype(float), spec['ref_covs']),
              AF.tangent_fixed(rob[None].astype(float), spec['ref_rob']),
              np.array([[f[c] for c in spec['hand_cols']]])]
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def predict_proba(window):
    """Class probabilities (order CLASSES) for one window."""
    M = _load()
    emg, imu, inew = _split(window)
    spec = M['emg_imu'] if imu is not None else M['emg_only']
    x = _features(emg, imu, inew, spec)
    L = sum(w * np.log(est.predict_proba(x)[0] + 1e-6) for est, w in spec['members'])
    p = np.exp(L - L.max())
    return p / p.sum()


def predict(window):
    """One 1.4 s window -> gesture name."""
    return CLASSES[int(np.argmax(predict_proba(window)))]


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    print(predict(rng.normal(size=(350, 8))), predict(rng.normal(size=(350, 14))))
