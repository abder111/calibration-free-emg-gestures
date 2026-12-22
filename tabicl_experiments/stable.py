"""Pairwise gesture discriminants using features whose contrasts transfer across recordings."""

import argparse
from itertools import combinations
from time import perf_counter

import numpy as np
from scipy.special import log_expit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from modal import ModalData, normal_scores
from model import OUTPUT, Data, distances, read_groups, score_cv, source_weights
from motion import prepare_input

PAIRS = tuple(combinations(range(6), 2))


class Evidence:
    def __init__(self, x, data):
        self.x = x
        self.files = np.unique(data.file)
        center, y = data.center, data.labels
        self.means = np.empty((len(self.files), 6, x.shape[1]))
        self.vars = np.empty_like(self.means)
        for i, file in enumerate(self.files):
            same = (data.file == file) & center
            for c in range(6):
                values = x[same & (y == c)]
                self.means[i, c], self.vars[i, c] = values.mean(0), values.var(0)

    def estimate(self, data, mask, q, similarity, count, locality):
        y = data.labels[mask]
        included = np.unique(data.file[mask])
        idx = np.searchsorted(self.files, included)
        means, variances = self.means[idx], self.vars[idx]
        weights = similarity / similarity.sum()
        weights = (1 - locality) / len(weights) + locality * weights
        w = source_weights(data, mask, included, weights)
        results = np.zeros((len(q), 6))
        x = self.x[mask]
        for a, b in PAIRS:
            delta = means[:, a] - means[:, b]
            within = .5 * (variances[:, a] + variances[:, b])
            center = np.average(delta, weights=weights, axis=0)
            transfer_var = np.average((delta - center) ** 2, weights=weights, axis=0)
            reliability = np.abs(center) / np.sqrt(.15 + .7 * transfer_var + .6 * np.average(within, weights=weights, axis=0))
            best = np.argsort(reliability)[-count:]
            selected = (y == a) | (y == b)
            target = y[selected] == a
            xab = x[selected][:, best]
            w_ab = w[selected].copy()
            for k in (False, True):
                match = target == k
                w_ab[match] /= (2 * w_ab[match].sum() / len(w_ab))
            scale = StandardScaler().fit(xab, sample_weight=w_ab)
            model = LogisticRegression(C=.018, max_iter=250).fit(scale.transform(xab), target, sample_weight=w_ab)
            z = model.decision_function(scale.transform(q[:, best]))
            results[:, a] += log_expit(z)
            results[:, b] += log_expit(-z)
        return softmax(results * .65, axis=1)


def representations(data, split):
    m = ModalData(data, split)
    x = prepare_input(split)
    # Gravity direction/fit, motion derivatives/spectra and IMU-only activity are the first blocks.
    return {
        'stable_joint': np.column_stack([normal_scores(x, data), m.emg_rank]),
        'stable_motion': np.column_stack([normal_scores(x[:, :108], data), m.imu_rank]),
    }


def run(action):
    train = Data('train')
    x = representations(train, 'train')
    estimators = {name: Evidence(a, train) for name, a in x.items()}
    target = Data('test') if action == 'submit' else train
    q = representations(target, 'test') if action == 'submit' else x
    groups = read_groups() if action == 'group' else {}
    p = {nm: np.full((len(target.file), 6), np.nan) for nm in x}
    for file in np.unique(target.file):
        if action == 'session':
            allowed = train.file != file
        elif action == 'group':
            allowed = np.array([groups[s] != groups[file] for s in train.file])
        else:
            allowed = np.ones(len(train.file), dtype=bool)
        d1, d2 = distances(train, target, allowed, file)
        similarity = softmax(-(.65 * d1 + .35 * d2) / (1.2 if d1.min() < 4.5 else 3.))
        local = .86 if d1.min() < 4.5 else .50
        m = target.center & (target.file == file)
        mask = allowed & (np.abs(train.offset) <= .16)
        for mode, est in estimators.items():
            p[mode][m] = est.estimate(train, mask, q[mode][m], similarity, 40 if mode == 'stable_joint' else 26, local)
    if action == 'submit':
        np.savez(OUTPUT / 'test_stable.npz', action_id=target.ids, **p)
        return
    mask = train.center
    p = {k: v[mask] for k, v in p.items()}
    score_cv(p, train.labels[mask], train.file[mask])
    np.savez(OUTPUT / f'stable_{action}.npz', labels=train.labels[mask], files=train.file[mask], **p)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['submit', 'group', 'session'])
    start = perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        run(parser.parse_args().action)
    print(f'{perf_counter() - start:.1f} seconds', flush=True)
