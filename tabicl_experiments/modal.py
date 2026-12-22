"""Independent EMG and IMU models with label-free empirical marginal normalization."""

import argparse
from time import perf_counter

import numpy as np
from scipy.special import ndtri, softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from model import CACHE, OUTPUT, Data, distances, mix, read_groups, sample_balance, score_cv, source_weights


class ModalData:
    def __init__(self, data, split):
        with np.load(CACHE) as stored:
            h = stored[f'hand_{split}']
            motion = stored[f'motion_{split}']
            muscle = stored[f'muscle_{split}']
        # Hand features are channel-major EMG summaries followed by IMU summaries.
        self.imu = np.column_stack([h[:, 120:], motion])
        self.muscle = np.column_stack([data.scaled[:, :360], data.new[:, :324], h[:, :120], muscle])
        self.imu_rank = normal_scores(self.imu, data)
        self.emg_rank = normal_scores(self.muscle, data)


def normal_scores(x, data):
    z = np.empty(x.shape, dtype=np.float32)
    percentiles = np.linspace(.035, .965, 21)
    for file in np.unique(data.file):
        m = data.file == file
        ref = x[m & data.center]
        if m.sum() < 3:
            raise ValueError('File normalization needs multiple windows')
        quantiles = np.quantile(ref, percentiles, axis=0)
        out = np.empty((m.sum(), x.shape[1]))
        a = x[m]
        for k in range(x.shape[1]):
            if quantiles[-1, k] - quantiles[0, k] < 1e-8:
                out[:, k] = 0
            else:
                out[:, k] = ndtri(np.interp(a[:, k], quantiles[:, k], percentiles))
        z[m] = out
    return z


def target(train, source, test, query, allow, file):
    m = test.center & (test.file == file)
    subset = allow & (np.abs(train.offset) <= .31)
    sessions = np.unique(train.file[subset])
    d1, d2 = distances(train, test, subset, file)
    imu_d = []
    for session in sessions:
        idx = train.center & (train.file == session)
        scale = np.maximum(np.std(source.imu[allow & train.center], axis=0), 1e-4)
        a = source.imu[idx] / scale
        b = query.imu[m] / scale
        imu_d.append(np.mean((np.median(a, axis=0) - np.median(b, axis=0)) ** 2) +
                     .2 * np.mean((np.std(a, axis=0) - np.std(b, axis=0)) ** 2))
    imu_d = np.array(imu_d)
    emg_d = .70 * d1 + .30 * d2
    emg_weight = softmax(-emg_d / (1.1 if d1.min() < 4.5 else 2.7))
    imu_weight = softmax(-imu_d / .15 - emg_d / 8)
    r = {}
    for key, x, q, weight, penalty in (
        ('imu_rank', source.imu_rank, query.imu_rank, imu_weight, .025),
        ('imu_raw', source.imu, query.imu, imu_weight, .028),
        ('emg_rank', source.emg_rank, query.emg_rank, emg_weight, .012),
    ):
        y = train.labels[subset]
        w = source_weights(train, subset, sessions, weight)
        balanced = (.17 + .83 * w) * sample_balance(y, .75)
        a, b = x[subset], q[m]
        scaler = StandardScaler().fit(a, sample_weight=balanced)
        a, b = np.clip(scaler.transform(a), -6, 6), np.clip(scaler.transform(b), -6, 6)
        lr = LogisticRegression(C=penalty, max_iter=320).fit(a, y, sample_weight=balanced)
        chosen = sessions[np.argsort(weight)[-3:]]
        local = np.isin(train.file[subset], chosen)
        lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto', priors=np.full(6, 1 / 6))
        lda.fit(a[local], y[local])
        r[key] = mix((lr.predict_proba(b), 1), (lda.predict_proba(b), .2))
    return m, r


def run(action):
    train = Data('train')
    a = ModalData(train, 'train')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if action == 'submit':
        test = Data('test')
        q = ModalData(test, 'test')
    else:
        test, q = train, a
    groups = read_groups() if action == 'group' else {}
    p = {nm: np.full((len(test.file), 6), np.nan) for nm in ('imu_rank', 'imu_raw', 'emg_rank')}
    for file in np.unique(test.file):
        allow = np.ones(len(train.file), dtype=bool)
        if action == 'group':
            allow = np.array([groups[s] != groups[file] for s in train.file])
        elif action == 'session':
            allow = train.file != file
        index, new = target(train, a, test, q, allow, file)
        for key, value in new.items():
            p[key][index] = value
    if action == 'submit':
        np.savez(OUTPUT / 'test_modal.npz', action_id=test.ids, **p)
        return
    mask = train.center
    p = {k: v[mask] for k, v in p.items()}
    score_cv(p, train.labels[mask], train.file[mask])
    np.savez(OUTPUT / f'modal_{action}.npz', labels=train.labels[mask], files=train.file[mask], **p)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['submit', 'group', 'session'])
    started = perf_counter()
    with threadpool_limits(1):
        run(parser.parse_args().action)
    print(f'{perf_counter() - started:.1f} seconds', flush=True)
