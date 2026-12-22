"""Align unlabeled cross-spectral covariance statistics before transfer from nearby training recordings."""

import argparse
from functools import cached_property
from time import perf_counter

import numpy as np
from scipy.linalg import expm
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from model import CACHE, OUTPUT, Data, distances, mix, read_groups, sample_balance, score_cv, vectorize
from common import invsqrtm, le_mean, logm, regularize

BANDS = (1, 3, 4, 5, 6, 7)
I, J = np.triu_indices(8, 1)
SKEW = np.zeros((len(I), 8, 8))
SKEW[np.arange(len(I)), I, J] = 1.
SKEW[np.arange(len(I)), J, I] = -1.


def align(target, source, reg):
    """Orthogonal correction from a regularized linearization of R B Rᵀ."""
    q = np.eye(8)
    k = np.zeros(len(I))
    scale = np.maximum(.25, np.linalg.norm(source, axis=(1, 2)) + np.linalg.norm(target, axis=(1, 2)))
    a, b = target / scale[:, None, None], source / scale[:, None, None]
    for _ in range(4):
        c = q @ a @ q.T
        jac = (SKEW[None] @ c[:, None] - c[:, None] @ SKEW[None]).transpose(0, 2, 3, 1).reshape(-1, len(I))
        delta = np.linalg.solve(jac.T @ jac + reg * np.eye(len(I)), jac.T @ (b - c).ravel() - reg * k)
        q = expm(np.einsum('g,gij->ij', delta, SKEW)) @ q
        k += delta
    return q


class Fingerprint:
    def __init__(self, cov, motion, center, offset=None, labels=None):
        full = le_mean(regularize(cov[center, 4]))
        diag = np.sqrt(np.diag(full))
        scaling = np.diag(1 / np.maximum(diag, 1e-8))
        base = scaling @ full @ scaling
        whiten = invsqrtm(.8 * base + .2 * np.eye(8)) @ scaling
        lc = logm(regularize(whiten @ cov @ whiten.T))
        self.location = lc[center].mean(axis=0)
        ref = lc[center] - self.location
        self.dispersion = np.sqrt(np.mean(np.sum(ref ** 2, axis=(-2, -1)), axis=0))
        self.spectral = (lc - self.location) / np.maximum(self.dispersion[:, None, None], .15)
        self.motion = motion[:, :68]
        if labels is not None:
            self.selection = np.abs(offset) <= .31
            self.y = labels[self.selection]

    def features(self, rotation=None):
        p = self.spectral if rotation is None else rotation @ self.spectral @ rotation.T
        normalized = vectorize(p)
        ev = np.linalg.eigvalsh(p).reshape(len(p), -1)
        return np.column_stack([normalized, .6 * ev, self.motion])

    @cached_property
    def experts(self):
        x = self.features()[self.selection]
        scale = StandardScaler().fit(x)
        a = np.clip(scale.transform(x), -6, 6)
        w = sample_balance(self.y, .75)
        lr = LogisticRegression(C=.036, max_iter=500).fit(a, self.y, sample_weight=w)
        et = ExtraTreesClassifier(n_estimators=380, max_features=.24, min_samples_leaf=2,
                                  n_jobs=2, random_state=91).fit(a, self.y, sample_weight=w)
        svm = SVC(C=3, probability=True, random_state=123).fit(a, self.y, sample_weight=w)
        return scale, lr, et, svm

    def transfer(self, target, reg):
        rotation = None if reg is None else align(target.location, self.location, reg)
        scale, lr, et, svm = self.experts
        q = np.clip(scale.transform(target.features(rotation)), -6, 6)
        return mix((lr.predict_proba(q), .75), (et.predict_proba(q), 1.25), (svm.predict_proba(q), 1.2))


def representations(data, split):
    with np.load(CACHE) as stored:
        cov = stored[f'spectra_{split}'][:, BANDS].astype(float)
    result = {}
    for file in np.unique(data.file):
        m = data.file == file
        if split == 'train':
            args = [data.offset[m], data.labels[m]]
        else:
            args = []
        result[file] = Fingerprint(cov[m], data.new[m, 324 + 184:], data.center[m], *args)
    return result


def infer(train, sources, target, query, allow, file):
    sessions = np.unique(train.file[allow])
    d1, d2 = distances(train, target, allow, file)
    dist = .45 * d1 + .55 * d2
    keep = np.argsort(dist)[:5]
    scale = .9 if d1.min() < 4.5 else 2.3
    w = softmax(-dist[keep] / scale)
    neighbors = sessions[keep]
    probs = {}
    for k, reg in [('axes', None), ('align', .35), ('alignstrong', .085)]:
        probs[k] = np.average([sources[s].transfer(query, reg) for s in neighbors], axis=0, weights=w)
    return probs


def run(action):
    train = Data('train')
    sources = representations(train, 'train')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    modes = ('axes', 'align', 'alignstrong')
    if action == 'submit':
        test = Data('test')
        test_spaces = representations(test, 'test')
        p = {nm: np.zeros((len(test.file), 6)) for nm in modes}
        allowed = np.ones(len(train.file), dtype=bool)
        for file in test_spaces:
            out = infer(train, sources, test, test_spaces[file], allowed, file)
            for k, v in out.items():
                p[k][test.file == file] = v
        np.savez(OUTPUT / 'test_alignment.npz', action_id=test.ids, **p)
        return
    groups = read_groups()
    p = {k: np.zeros((len(train.file), 6)) for k in modes}
    for file in np.unique(train.file):
        allowed = train.file != file
        if action == 'group':
            allowed = np.array([groups[s] != groups[file] for s in train.file])
        predicted = infer(train, sources, train, sources[file], allowed, file)
        for k, v in predicted.items():
            p[k][train.file == file] = v
    m = train.center
    score_cv({k: v[m] for k, v in p.items()}, train.labels[m], train.file[m])
    np.savez(OUTPUT / f'alignment_{action}.npz', labels=train.labels[m], files=train.file[m], **{k: v[m] for k, v in p.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['submit', 'group', 'session'])
    started = perf_counter()
    with threadpool_limits(1):
        run(parser.parse_args().action)
    print(f'{perf_counter() - started:.1f} seconds', flush=True)
