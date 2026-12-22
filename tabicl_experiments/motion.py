"""Independent 1.4-second prediction from motion, EMG and their coupling."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from scipy import signal
from scipy.integrate import cumulative_trapezoid
from threadpoolctl import threadpool_limits

from features import CACHE, CLASSES, ROOT, SESSIONS, centered, extract, logpower, robust_signal, test_windows, train_windows
from modal import normal_scores
from model import OUTPUT, Data, distances, mix, read_groups, sample_balance, score_cv, source_weights

FEATURE_CACHE = ROOT / 'cache' / 'aura_motion_features.npz'
LIVE_WEIGHT = OUTPUT / 'motion_model.joblib'
IMU_BINS = 64
DURATION = 1.4
PASS = signal.butter(3, [20, 105], 'bandpass', fs=250, output='sos')
NOTCHES = [signal.iirnotch(f, 9, 250) for f in (50, 60)]


def resample(x):
    length = max(len(x) - 1, 1)
    t = np.linspace(0, length, IMU_BINS)
    old = np.arange(len(x))
    return np.column_stack([np.interp(t, old, v) for v in x.T])


def estimate_gravity(acc, gyro):
    theta = centered(cumulative_trapezoid(gyro * (np.pi / 180), dx=DURATION / (IMU_BINS - 1), axis=0, initial=0))
    w = np.zeros((len(theta), 3, 3))
    w[:, 2, 1], w[:, 0, 2], w[:, 1, 0] = theta.T
    x = (w.transpose(0, 2, 1) - w).reshape(-1, 3)
    y = acc.ravel()
    reg = .04 * np.mean(np.sum(x ** 2, axis=0)) + .0002
    gravity = np.linalg.solve(x.T @ x + reg * np.eye(3), x.T @ y)
    residual = centered((y - x @ gravity).reshape(-1, 3))
    fraction = 1 - np.sum(residual ** 2) / max(np.sum(y ** 2), 1e-8)
    return np.r_[gravity / max(.05, np.linalg.norm(gravity)), np.linalg.norm(gravity), fraction,
                 logpower((residual ** 2).mean(axis=0))]


def signal_features(emg, imu, fresh):
    imu = np.asarray(imu, dtype=float)
    keep = None if fresh is None else np.asarray(fresh, dtype=bool)
    m = imu if keep is None or np.count_nonzero(keep) < 10 else imu[keep]
    m = signal.savgol_filter(centered(resample(m)), 9, 2, axis=0)
    a, g = m[:, :3], m[:, 3:]
    angle = estimate_gravity(a, g)
    result = [angle]
    for triad in (a, g):
        d = np.diff(triad, axis=0)
        n = np.linalg.norm(triad, axis=1)
        g_len = np.linalg.norm(d, axis=1)
        var = (triad ** 2).mean(0)
        corr = np.corrcoef(triad.T)
        taper = triad * np.hanning(IMU_BINS)[:, None]
        fft = np.abs(np.fft.rfft(taper, axis=0))[1:] ** 2
        result.extend([
            logpower(var), logpower((d ** 2).mean(0)), logpower(np.quantile(n, [.25, .6, .9])),
            logpower(np.quantile(g_len, [.4, .8])), np.quantile(triad, [.15, .85], axis=0).ravel(),
            np.quantile(centered(triad) / (np.sqrt(var) + 1e-6), [.10, .9], axis=0).ravel(),
            logpower(np.array([part.sum(0) for part in np.split(fft, [3, 7, 14])])).ravel(),
            logpower(np.array([np.mean(part ** 2, axis=0) for part in np.array_split(triad, 4)])).ravel(),
            corr[np.triu_indices(3, 1)],
        ])
    x = signal.sosfiltfilt(PASS, robust_signal(np.asarray(emg, dtype=float)), axis=0)
    for b, c in NOTCHES:
        x = signal.filtfilt(b, c, x, axis=0)
    x = x[8:-8]
    envelope = np.column_stack([np.mean(block ** 2, axis=0) for block in np.array_split(x, 8)]).T
    envelope = np.sqrt(np.maximum(envelope, 1e-9))
    rows = np.column_stack([envelope / (np.mean(envelope, axis=0) + 1e-6),
                            np.stack([np.sqrt(np.mean(block ** 2, axis=0)) for block in np.array_split(m, 8)])])
    z = centered(rows)
    z /= np.sqrt((z ** 2).sum(0)) + 1e-6
    coupling = (z[:, :8].T @ z[:, 8:])
    activity = logpower(np.mean(envelope ** 2, axis=0))
    ratios = activity - np.mean(activity)
    result.extend([coupling.ravel(), np.median(coupling, axis=0), activity, np.sort(ratios),
                   np.abs(np.fft.rfft(ratios))[1:], np.sort(np.quantile(envelope, .3, axis=0)),
                   np.sort(np.quantile(envelope, .85, axis=0)),
                   logpower(np.sort(np.linalg.eigvalsh((x.T @ x) / len(x)))),
                   ])
    return np.nan_to_num(np.concatenate(result), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_train(session):
    rows = [(meta, signal_features(*window)) for meta, window in train_windows(session)]
    return tuple(map(np.asarray, zip(*rows)))


def build_test(file):
    rows = [(meta, signal_features(*window)) for meta, window in test_windows(file)]
    return tuple(map(np.asarray, zip(*rows)))


def build():
    with ProcessPoolExecutor(max_workers=4) as pool:
        train = list(pool.map(build_train, SESSIONS))
        test = list(pool.map(build_test, range(1, 6)))
    tm, tr = map(np.concatenate, zip(*train))
    qm, te = map(np.concatenate, zip(*test))
    with np.load(CACHE) as original:
        if not (np.array_equal(tm, original['train_meta']) and np.array_equal(qm, original['test_meta'])):
            raise ValueError('Motion windows do not match main extracted windows')
    np.savez(FEATURE_CACHE, train=tr, test=te)


def more_features(x, base):
    _, _, hand, _, emg, imu = base
    return np.concatenate([x, hand[..., 120:], emg, imu], axis=-1).astype(np.float32)


def prepare_input(split):
    with np.load(FEATURE_CACHE) as features, np.load(CACHE) as base:
        x = more_features(features[split], [None, None, base[f'hand_{split}'], None,
                                            base[f'muscle_{split}'], base[f'motion_{split}']])
    return x


def model(x, y, w, seed=51):
    return LGBMClassifier(n_estimators=250, learning_rate=.04, num_leaves=17, max_depth=6,
                          min_child_samples=15, reg_lambda=2., subsample=.85, subsample_freq=1,
                          colsample_bytree=.72, random_state=seed, n_jobs=3, verbosity=-1).fit(x, y, sample_weight=w)


class LiveMotion:
    def __init__(self, path=LIVE_WEIGHT):
        self.model = joblib.load(path)

    def predict_proba_window(self, emg, imu, imu_new=None):
        x = more_features(signal_features(emg, imu, imu_new), extract(emg, imu, imu_new))
        return self.model.predict_proba(x[None])[0]

    def predict_window(self, emg, imu, imu_new=None):
        return CLASSES[int(self.predict_proba_window(emg, imu, imu_new).argmax())]


def run(action):
    train = Data('train')
    x = prepare_input('train')
    x_rank = normal_scores(x, train)
    groups = read_groups() if action == 'group' else {}
    pnames = ('motion_live', 'motion_batch', 'motion_weighted')
    if action == 'submit':
        query = Data('test')
        q = prepare_input('test')
        folds = {file: [file] for file in np.unique(query.file)}
        q_rank = normal_scores(q, query)
    else:
        query, q, q_rank = train, x, x_rank
        keys = [groups[s] if action == 'group' else s for s in np.unique(train.file)]
        folds = {fold: [s for s, k in zip(np.unique(train.file), keys) if k == fold] for fold in sorted(set(keys))}
    p = {nm: np.full((len(query.file), 6), np.nan) for nm in pnames}
    for members in folds.values():
        if action == 'submit' and members != next(iter(folds.values())):
            hold = fit_src
        else:
            allow = np.ones(len(train.file), dtype=bool) if action == 'submit' else ~np.isin(train.file, members)
            hold = allow & (np.abs(train.offset) <= .31)
            y = train.labels[hold]
            w = sample_balance(y, .75)
            raw, ranked = model(x[hold], y, w), model(x_rank[hold], y, w, 52)
            fit_src = hold
            if action == 'submit':
                joblib.dump(raw, LIVE_WEIGHT, compress=3)
        for f in members:
            m = query.center & (query.file == f)
            p['motion_live'][m] = raw.predict_proba(q[m])
            p['motion_batch'][m] = ranked.predict_proba(q_rank[m])
            dist = distances(train, query, hold, f)
            d = .66 * dist[0] + .34 * dist[1]
            source = np.unique(train.file[hold])
            w = np.exp(-(d - d.min()) / (1.4 if d.min() < 4.5 else 3.5))
            w = source_weights(train, hold, source, w) * .8 + .2
            near = model(x_rank[hold], train.labels[hold], w * sample_balance(train.labels[hold], .75), 53)
            p['motion_weighted'][m] = mix((near.predict_proba(q_rank[m]), 1.0), (p['motion_batch'][m], .35))
        print(f'{action}, files={members}', flush=True)
    if action == 'submit':
        np.savez(OUTPUT / 'test_motion.npz', action_id=query.ids, **p)
        return
    mask = train.center
    p = {k: v[mask] for k, v in p.items()}
    score_cv(p, train.labels[mask], train.file[mask])
    np.savez(OUTPUT / f'motion_{action}.npz', labels=train.labels[mask], files=train.file[mask], **p)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'submit', 'group', 'session'])
    action = parser.parse_args().action
    started = perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        build() if action == 'prepare' else run(action)
    print(f'{perf_counter() - started:.1f} seconds', flush=True)
