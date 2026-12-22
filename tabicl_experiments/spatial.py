"""Supervised spatial filtering of band covariance, using only training gesture labels."""

import argparse
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from model import CACHE, OUTPUT, Data, distances, mix, read_groups, sample_balance, source_weights, trees
from common import invsqrtm, le_mean, regularize

BANDS = (1, 3, 4, 5, 6, 7)
PAIRS = ((0, 4), (0, 3), (0, 5), (1, 2), (1, 5), (2, 3), (3, 4), (4, 5))


def spatial_input(split, data):
    with np.load(CACHE) as stored:
        covariance = regularize(stored[f'spectra_{split}'][:, BANDS].astype(float))
    transform = [np.empty_like(covariance) for _ in range(3)]
    for file in np.unique(data.file):
        mask = data.file == file
        ref = covariance[mask & data.center]
        file_cov = le_mean(ref)
        white = invsqrtm(file_cov)
        diag = np.sqrt(np.diagonal(file_cov, axis1=-2, axis2=-1))
        normalized = covariance[mask] / (diag[..., None] * diag[..., None, :])
        transform[0][mask] = normalized
        transform[1][mask] = white @ covariance[mask] @ white
        # A regularized high-pass spatial transform attenuates background common-mode noise.
        white_diag = invsqrtm(.6 * le_mean(ref / (diag[..., None] * diag[..., None, :])) + .4 * np.eye(8))
        transform[2][mask] = white_diag @ normalized @ white_diag
    return np.concatenate(transform, axis=1)


def class_covariances(x, y, w):
    return np.stack([np.average(x[y == label], axis=0, weights=w[y == label]) for label in range(6)])


def spatial_filters(x, y, w):
    class_cov = class_covariances(x, y, w)
    filters = []
    for a, b in [(label, None) for label in range(6)] + list(PAIRS):
        left = class_cov[a]
        right = (class_cov.sum(0) - left) / 5 if b is None else class_cov[b]
        bank = []
        for aa, bb in zip(left, right):
            eps = .04 * np.trace(aa + bb) / len(aa)
            _, v = eigh(aa + eps * np.eye(8), aa + bb + 2 * eps * np.eye(8))
            bank.append(v[:, [0, 1, -2, -1]])
        filters.append(np.stack(bank))
    return np.concatenate(filters, axis=2)


def spatial_power(cov, filters):
    x = np.einsum('bci,nbcd,bdi->nbi', filters, cov, filters, optimize=True)
    return np.log(np.maximum(x, 1e-8)).reshape(len(cov), -1)


def predict(train, reference, targets, bank, allow, file):
    centers = targets.center & (targets.file == file)
    ix = np.flatnonzero(centers)
    select = allow & (np.abs(train.offset) <= .16)
    sessions = np.unique(train.file[select])
    d1, d2 = distances(train, targets, select, file)
    d = .7 * d1 + .3 * d2
    scale = 1.15 if d1.min() < 4.5 else 3.25
    importance = np.exp(-(d - d.min()) / scale)
    importance /= importance.sum()
    w = source_weights(train, select, sessions, importance)
    w = .18 + .82 * w
    labels = train.labels[select]
    filters = spatial_filters(reference[select], labels, w)
    x = spatial_power(reference[select], filters)
    q = spatial_power(bank[ix], filters)
    # Eigenfilter log-powers and amplitude/motion summaries use only the input signals.
    start = 324
    x = np.column_stack([x, train.new[select, start:start + 252]])
    q = np.column_stack([q, targets.new[ix, start:start + 252]])
    s = StandardScaler().fit(x, sample_weight=w)
    balance = sample_balance(labels, .75)
    lr = LogisticRegression(C=.018, max_iter=500).fit(s.transform(x), labels, sample_weight=w * balance)
    et = trees(x, labels, w * balance, seed=18, count=350)
    local = np.isin(train.file[select], sessions[np.argsort(d)[:max(2, sum(d < d.min() + 2.0))]])
    lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto', priors=np.full(6, 1 / 6))
    lda.fit(s.transform(x[local]), labels[local])
    p = mix((et.predict_proba(q), 1.4), (lr.predict_proba(s.transform(q)), 1.1),
            (lda.predict_proba(s.transform(q)), .5 if d1.min() < 4.5 else .22))
    return ix, p


def run(mode):
    train = Data('train')
    source = spatial_input('train', train)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if mode == 'submit':
        target = Data('test')
        target_bank = spatial_input('test', target)
        p = np.zeros((len(target.file), 6))
        for file in np.unique(target.file):
            ix, p_i = predict(train, source, target, target_bank, np.ones(len(train.file), dtype=bool), file)
            p[ix] = p_i
            print(f'predicted {len(ix)} actions from file {file}', flush=True)
        np.savez(OUTPUT / 'test_spatial.npz', action_id=target.ids, spatial=p)
        return
    groups = read_groups()
    p = np.zeros((len(train.file), 6))
    for file in np.unique(train.file):
        allowed = train.file != file
        if mode == 'group':
            allowed = np.array([groups[s] != groups[file] for s in train.file])
        ix, p_i = predict(train, source, train, source, allowed, file)
        p[ix] = p_i
        print(f'session {file:2d} macro-F1 {f1_score(train.labels[ix], p_i.argmax(1), average="macro"):.4f}', flush=True)
    c = train.center
    print(f'Overall macro-F1 {f1_score(train.labels[c], p[c].argmax(1), average="macro"):.4f}', flush=True)
    np.savez(OUTPUT / f'spatial_{mode}.npz', labels=train.labels[c], files=train.file[c], spatial=p[c])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['submit', 'group', 'session'])
    start = perf_counter()
    with threadpool_limits(1):
        run(parser.parse_args().mode)
    print(f'{perf_counter() - start:.1f} seconds', flush=True)
