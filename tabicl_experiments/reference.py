"""Rebuild the S4/S5-style baseline with train_23 excluded before all model fitting."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.special import softmax
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from model import OUTPUT, ROOT, CLASSES, mix, read_groups, score_cv, source_selection
from features import CACHE, SESSIONS, legacy_features
from common import ACC, CH, GYR, guided_segments, load_train, logm, rec_z, regularize, stretch, tangent

FEATURE_CACHE = ROOT / 'cache' / 'aura_reference_features.npz'
CLUSTERS = 5


def training_windows(file):
    df = load_train(file)
    t = df.t.to_numpy()
    emg, imu = df[CH].to_numpy(), df[ACC + GYR].to_numpy()
    imu_new = df.imu_new.to_numpy()
    covariances, scatters, hand, meta = [], [], [], []
    for seg, row in guided_segments(df).iterrows():
        if row.dur < 1.3:
            continue
        start = (row.t0 + row.t1 - 1.4) / 2
        for offset in (np.round(np.linspace(-.08, .08, 5), 3) if row.label == 'rest' else
                       np.round(np.linspace(-.8, .8, 17), 3)):
            left = start + offset
            if left < row.t0 - .03 or left + 1.4 > row.t1 + .03:
                continue
            first, final = np.searchsorted(t, (left, left + 1.4))
            if final - first < 100:
                continue
            aa, bb = emg[first:final], imu[first:final]
            c, r, h = legacy_features({'emg': (aa - aa.mean(0)).astype(np.float32),
                                        'imu': (bb - bb.mean(0)).astype(np.float32), 'inew': imu_new[first:final]})
            covariances.append(c)
            scatters.append(r)
            hand.append(list(h.values()))
            meta.append((file, seg, int(np.flatnonzero(CLASSES == row.label)[0]), min(4, int(row.gidx) // 6), offset))
    return tuple(map(np.asarray, (meta, covariances, scatters, hand)))


def prepare():
    with ProcessPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(training_windows, SESSIONS))
    meta, c, r, h = map(np.concatenate, zip(*outputs))
    np.savez(FEATURE_CACHE, meta=meta, classic=c, scatter=r, hand=h)
    print(f'{len(meta)} windows from {len(SESSIONS)} training recordings', flush=True)


def feature_matrix(files, center, cov, robust, hand):
    t1 = tangent(cov, files, 'rec', ref_mask=center)
    t2 = tangent(robust, files, 'rec', ref_mask=center)
    h = rec_z(np.nan_to_num(hand), files, ref_mask=center)
    return (np.column_stack([t1, t2, h]), np.column_stack([stretch(t1, files, center), stretch(t2, files, center), h]))


class ReferenceData:
    def __init__(self, split):
        if split == 'train':
            with np.load(FEATURE_CACHE) as d:
                m = d['meta']
                c, r, h = [d[k].astype(float) for k in ('classic', 'scatter', 'hand')]
            self.file = m[:, 0].astype(int)
            self.offset = m[:, 4]
            self.center = self.offset == 0
            self.y = m[:, 2].astype(int)
            self.subtypes = np.where(self.y == 0, m[:, 3].astype(int), self.y + CLUSTERS - 1)
        else:
            with np.load(CACHE) as d:
                m = d['test_meta']
                c, r, h = [d[f'{a}_test'].astype(float) for a in ('classic', 'scatter', 'hand')]
            self.file, self.ids = m[:, 0].astype(int), m[:, 1]
            self.center = np.ones(len(m), dtype=bool)
        self.x, self.stretched = feature_matrix(self.file, self.center, c, r, h)
        band_log = logm(regularize(c))
        i, j = np.triu_indices(8)
        self.match = band_log[..., i, j].reshape(len(c), -1)
        self.files = np.unique(self.file)
        if split == 'train':
            self.stats = [precompute(x, self.file, self.subtypes) for x in (self.x, self.stretched)]


def precompute(x, groups, labels):
    result = {}
    for group in np.unique(groups):
        m = groups == group
        a, b = x[m], labels[m]
        prototypes = np.array([a[b == k].mean(0) if np.any(b == k) else a.mean(0) for k in range(10)])
        offsets = a - prototypes[b]
        result[group] = prototypes, offsets.T @ offsets, len(a)
    return result


def shrinkage_lda(statistics, all_sources, chosen, query):
    covs = [sum(statistics[j][1] for j in source) / max(sum(statistics[j][2] for j in source) - 1, 1)
            for source in (all_sources, chosen)]
    cov = .5 * (covs[0] + covs[1])
    dim = len(cov)
    cov = .7 * cov + .3 * np.trace(cov) / dim * np.eye(dim)
    mu = np.mean([statistics[source][0] for source in chosen], axis=0)
    right = np.linalg.solve(cov, mu.T)
    logits = query @ right - .5 * np.sum(mu.T * right, axis=0)
    mass = np.r_[np.full(CLUSTERS, 1 / (6 * CLUSTERS)), np.full(5, 1 / 6)]
    return collapse(softmax(logits + np.log(mass), axis=1))


def collapse(p):
    return np.column_stack([p[:, :CLUSTERS].sum(axis=1), p[:, CLUSTERS:]])


def distance(train, test, allowed, target):
    s = StandardScaler().fit(train.match[train.center & np.isin(train.file, allowed)])
    b = s.transform(test.match[test.center & (test.file == target)])
    b_mass = 2 * pdist(b).sum() / len(b) ** 2
    result = []
    for source in allowed:
        a = s.transform(train.match[train.center & (train.file == source)])
        result.append(2 * cdist(a, b).mean() - 2 * pdist(a).sum() / len(a) ** 2 - b_mass)
    return np.asarray(result)


def rbf_svm(x, y, q):
    scale = StandardScaler().fit(x)
    a, b = scale.transform(x), scale.transform(q)
    gamma = 1.0 / (a.shape[1] * np.maximum(a.var(), 1e-8))
    def kernel(u, v):
        dsq = np.sum(u ** 2, axis=1)[:, None] + np.sum(v ** 2, axis=1) - 2 * (u @ v.T)
        return np.exp(-gamma * np.maximum(0, dsq))
    clf = SVC(C=1., kernel='precomputed', probability=True, random_state=0)
    return clf.fit(kernel(a, a), y).predict_proba(kernel(b, a))


def infer(train, test, sources, file, seeds):
    d = distance(train, test, sources, file)
    far = int(d.min() > 4.5)
    chosen = sources[source_selection(d)]
    sel = np.isin(train.file, chosen)
    target = test.center & (test.file == file)
    x, query = (train.stretched, test.stretched[target]) if far else (train.x, test.x[target])
    q = StandardScaler().fit(x[sel])
    lr = LogisticRegression(C=.01, max_iter=500).fit(q.transform(x[sel]), train.y[sel]).predict_proba(q.transform(query))
    window = sel & (np.abs(train.offset) <= .3)
    svm = rbf_svm(x[window], train.y[window], query)
    lda = shrinkage_lda(train.stats[far], sources, chosen, query)
    rest = sel & (train.y == 0)
    # Signal-derived rest clusters keep the alternate reference independent of the guided block schedule.
    style = StandardScaler().fit(x[rest, :360])
    r = KMeans(n_clusters=CLUSTERS, random_state=19, n_init=5).fit(style.transform(x[rest & train.center, :360]))
    subtypes = train.subtypes.copy()
    subtypes[rest] = r.predict(style.transform(x[rest, :360]))
    views = []
    for ty in (train.subtypes, subtypes):
        trees = [ExtraTreesClassifier(400, max_features=.1, min_samples_leaf=3, n_jobs=3, random_state=seed)
                 .fit(x[sel], ty[sel]).predict_proba(query) for seed in range(seeds)]
        views.append(collapse(np.mean(trees, axis=0)))
    return target, {'s4': mix((lda, 1), (lr, 1), (svm, 1), (views[0], 1)),
                    's5': mix((lda, .5), (lr, .5), (svm, 1), (views[0], 1.5)),
                    's5_signal': mix((lr, .5), (svm, 1), (views[1], 1.5))}, d.min()


def run(action):
    train = ReferenceData('train')
    test = ReferenceData('test') if action == 'submit' else train
    groups = read_groups() if action == 'group' else {}
    p = {nm: np.full((len(test.file), 6), np.nan) for nm in ('s4', 's5', 's5_signal')}
    near = np.full(len(test.file), np.nan)
    for file in test.files:
        if action == 'group':
            sources = np.array([s for s in train.files if groups[s] != groups[file]])
        elif action == 'session':
            sources = train.files[train.files != file]
        else:
            sources = train.files
        m, out, d = infer(train, test, sources, file, 3 if action == 'submit' else 1)
        for k, v in out.items():
            p[k][m] = v
        near[m] = d
        print(f'{action}, file={file} d={d:.3f}', flush=True)
    if action == 'submit':
        np.savez(OUTPUT / 'test_reference.npz', action_id=test.ids, distance=near, **p)
        return
    mask = train.center
    p = {k: v[mask] for k, v in p.items()}
    score_cv(p, train.y[mask], train.file[mask])
    np.savez(OUTPUT / f'reference_{action}.npz', labels=train.y[mask], files=train.file[mask], distance=near[mask], **p)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'submit', 'group', 'session'])
    action = parser.parse_args().action
    started = perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        prepare() if action == 'prepare' else run(action)
    print(f'{perf_counter() - started:.1f} seconds', flush=True)
