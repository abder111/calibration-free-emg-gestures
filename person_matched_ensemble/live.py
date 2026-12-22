"""Single-window (live) mode: every 1.4 s window is classified on its own.

No per-file statistics, no warm-up, no calibration, no person matching, no class counts or proportions. Each window
goes through the same per-window feature code as the batch pipeline (build_features.one): FFT band covariances,
robust covariances and hand-crafted EMG/IMU features. Covariances are mapped to tangent space at a FIXED reference
(the log-Euclidean mean of the training windows, stored in the model file), then a general ExtraTrees model trained
on all 28 train sessions predicts the gesture.

    python live.py train              # -> claude_cache/live_model.pkl  (needs build_features.py output)
    python live.py cv                 # leave-one-session-out CV of this mode (argmax macro-F1)
    python live.py submit <name>      # reads test/*.xlsx and feeds the windows ONE AT A TIME -> outputs/claude/<name>.csv

API for a live stream:
    from live import LiveModel
    lm = LiveModel.load()
    label = lm.predict_window(emg, imu, imu_new)   # emg (n,8), imu (n,6) = ax ay az gx gy gz, imu_new (n,) 0/1
"""
import sys, time, pickle, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from common import *
from build_features import one

ET_PARAMS = dict(n_estimators=300, max_features=0.1, min_samples_leaf=3, random_state=0)
MODEL_PATH = CACHE / 'live_model.pkl'


def _features(covs, rob, hand, gref_c, gref_r):
    return np.c_[tangent(covs, None, 'global', global_ref=gref_c), tangent(rob, None, 'global', global_ref=gref_r), hand]


def _train_data():
    meta = pd.read_parquet(CACHE / 'meta_train.parquet')
    Z = np.load(CACHE / 'features.npz')
    H = pd.read_parquet(CACHE / 'hand_train.parquet')
    covs, rob = Z['covs'].astype(float), Z['rob'].astype(float)
    cen = meta.center.values
    gref_c = np.stack([le_mean(regularize(covs[cen, b])) for b in range(covs.shape[1])])
    gref_r = np.stack([le_mean(regularize(rob[cen, b])) for b in range(rob.shape[1])])
    return meta, _features(covs, rob, H.values, gref_c, gref_r), list(H.columns), gref_c, gref_r


class LiveModel:
    def __init__(self, clf, cols, gref_c, gref_r):
        self.clf, self.cols, self.gref_c, self.gref_r = clf, cols, gref_c, gref_r

    @staticmethod
    def train(n_jobs=-1):
        meta, X, cols, gref_c, gref_r = _train_data()
        clf = ExtraTreesClassifier(n_jobs=n_jobs, **ET_PARAMS).fit(X, meta.label.values)
        lm = LiveModel(clf, cols, gref_c, gref_r)
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(lm.__dict__, f, protocol=4)
        return lm

    @staticmethod
    def load(path=MODEL_PATH):
        with open(path, 'rb') as f:
            d = pickle.load(f)
        return LiveModel(d['clf'], d['cols'], d['gref_c'], d['gref_r'])

    def predict_proba_window(self, emg, imu, imu_new):
        emg = np.asarray(emg, np.float64); imu = np.asarray(imu, np.float64)
        r = dict(emg=(emg - emg.mean(0)).astype(np.float32), imu=(imu - imu.mean(0)).astype(np.float32),
                 inew=np.asarray(imu_new, np.int8))
        covs, rob, f = one(r)
        x = _features(covs[None].astype(float), rob[None].astype(float), np.array([[f[c] for c in self.cols]]),
                      self.gref_c, self.gref_r)
        return self.clf.predict_proba(x)[0]

    def predict_window(self, emg, imu, imu_new):
        return CLASSES[int(np.argmax(self.predict_proba_window(emg, imu, imu_new)))]


def run_cv():
    t0 = time.time()
    meta, X, _, _, _ = _train_data()
    y, s, cen = meta.label.values, meta.session.values, meta.center.values
    P = np.zeros((cen.sum(), 6)); yc, sc = y[cen], s[cen]
    for ss in range(1, N_TRAIN + 1):
        tr = s != ss
        P[sc == ss] = ExtraTreesClassifier(n_jobs=-1, **ET_PARAMS).fit(X[tr], y[tr]).predict_proba(X[cen & (s == ss)])
        print(f'session {ss:2d}: macro-F1 {f1_score(yc[sc == ss], P[sc == ss].argmax(1), average="macro"):.3f}', flush=True)
    per = [f1_score(yc[sc == k], P[sc == k].argmax(1), average='macro') for k in range(1, N_TRAIN + 1)]
    print(f'LIVE single-window CV argmax macro-F1: global {f1_score(yc, P.argmax(1), average="macro"):.3f} | '
          f'per-recording mean {np.mean(per):.3f} [{time.time() - t0:.0f}s]')


def run_submit(name):
    t0 = time.time()
    lm = LiveModel.load() if MODEL_PATH.exists() else LiveModel.train()
    pred = {}
    for f in range(1, N_TEST + 1):
        df = load_test(f)
        for aid, w in df.groupby('action_id', sort=False):      # one window at a time, nothing shared between windows
            pred[aid] = lm.predict_window(w[CH].values, w[ACC + GYR].values, w.imu_new.values)
        print(f'test_{f}: done', flush=True)
    sub = pd.read_csv(PROJECT / 'sample_submission.csv')
    sub['gesture'] = sub.action_id.map(pred)
    assert sub.gesture.notna().all() and sub.action_id.is_unique
    out = PROJECT / 'outputs' / 'claude' / f'{name}.csv'; out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    print('wrote', out, sub.gesture.value_counts().to_dict(), f'[{time.time() - t0:.0f}s]')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'train'
    if cmd == 'train':
        LiveModel.train(); print('saved', MODEL_PATH)
    elif cmd == 'cv':
        run_cv()
    else:
        run_submit(sys.argv[2] if len(sys.argv) > 2 else 'submission_live')
