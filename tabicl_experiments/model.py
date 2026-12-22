"""Aura batch and single-window classifiers, with group-separated evaluation."""

import argparse
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.special import softmax
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from features import CACHE, CLASSES, ROOT, extract
from common import IU, WU, invsqrtm, le_mean, logm, regularize

OUTPUT = ROOT / 'outputs' / 'aura_signal'
NAMES = ('classic', 'scatter', 'hand', 'spectra', 'muscle', 'motion')
CLASSES = np.array(CLASSES)
REST_CLUSTERS = 4


def vectorize(m):
    return (m[..., IU[0], IU[1]] * WU).reshape(len(m), -1)


def tangent(cov, reference):
    white = invsqrtm(reference)
    return vectorize(logm(white @ cov @ white))


def file_features(covs, arrays, centers):
    spd = [regularize(c) for c in covs]
    vectors = [tangent(c, le_mean(c[centers])) for c in spd]
    scaled = []
    for v in vectors:
        bands = v.reshape(len(v), -1, 36)
        rms = np.sqrt(np.mean(np.sum(bands[centers] ** 2, axis=2), axis=0))
        scaled.append((bands / np.maximum(rms[None, :, None], 0.1)).reshape(v.shape))
    relative = []
    rank = []
    for a in arrays:
        ref = a[centers]
        mean, sd = ref.mean(0), ref.std(0)
        relative.append(np.clip((a - mean) / np.maximum(sd, 1e-5), -8, 8))
        quantiles = np.quantile(ref, [.1, .25, .5, .75, .9], axis=0)
        den = np.maximum(quantiles[3] - quantiles[1], .1 * sd + 1e-5)
        rank.append(np.arcsinh((a - quantiles[2]) / den))
    original = np.column_stack([*vectors[:2], relative[0]])
    original_stretch = np.column_stack([*scaled[:2], relative[0]])
    newer = np.column_stack([scaled[2], relative[1], relative[2], rank[1], rank[2]])
    return original, original_stretch, newer


def individual_features(covs, arrays):
    raw = [vectorize(logm(regularize(c))) for c in covs]
    shape = [vectorize(logm(regularize(c / np.maximum(np.trace(c, axis1=-2, axis2=-1)[..., None, None], 1e-9))))
             for c in covs]
    return np.column_stack(raw + shape + list(arrays)).astype(np.float32)


class Data:
    def __init__(self, split):
        with np.load(CACHE) as stored:
            self.meta = stored[f'{split}_meta']
            arrays = {name: stored[f'{name}_{split}'] for name in NAMES}
        self.file = self.meta[:, 0].astype(int)
        self.center = self.meta[:, 4].astype(float) == 0 if split == 'train' else np.ones(len(self.file), dtype=bool)
        covs = [arrays[name].astype(float) for name in ('classic', 'scatter', 'spectra')]
        signals = [arrays[name].astype(float) for name in ('hand', 'muscle', 'motion')]
        self.raw = individual_features(covs, signals)
        self.fingerprint = vectorize(logm(regularize(covs[0])))
        self.fingerprint_new = vectorize(logm(regularize(covs[2][:, :8])))
        features = []
        positions = []
        for file in np.unique(self.file):
            ix = np.flatnonzero(self.file == file)
            positions.extend(ix)
            features.append(file_features([a[ix] for a in covs], [a[ix] for a in signals], self.center[ix]))
        order = np.argsort(positions)
        self.x, self.scaled, self.new = (np.concatenate(part)[order] for part in zip(*features))
        if split == 'train':
            self.labels = self.meta[:, 2].astype(int)
            self.block = self.meta[:, 3].astype(int)
            self.segment = self.meta[:, 1].astype(int)
            self.offset = self.meta[:, 4]
            self.ids = self.file.astype(str)
        else:
            self.ids = self.meta[:, 1]


def distances(train, targets, allow, file):
    indices = targets.center & (targets.file == file)
    source = allow & train.center
    results = []
    for a, b in ((train.fingerprint, targets.fingerprint), (train.fingerprint_new, targets.fingerprint_new)):
        scale = StandardScaler().fit(a[source])
        query = np.clip(scale.transform(b[indices]), -12, 12)
        within = 2 * pdist(query).sum() / len(query) ** 2
        measured = []
        for session in np.unique(train.file[source]):
            ref = np.clip(scale.transform(a[(train.file == session) & source]), -12, 12)
            between = cdist(query, ref).mean()
            measured.append(2 * between - within - 2 * pdist(ref).sum() / len(ref) ** 2)
        results.append(np.asarray(measured))
    return results


def source_weights(train, allow, sessions, weights):
    table = np.zeros(train.file.max() + 1)
    table[sessions] = weights
    w = table[train.file[allow]]
    return w / w.mean()


def source_selection(d, margin=5.0):
    near = np.argsort(d)
    near = near[d[near] < d.min() + margin]
    gaps = np.diff(d[near])
    if len(gaps) and np.max(gaps) >= 2.0 and np.argmax(gaps) >= 1:
        near = near[:np.argmax(gaps) + 1]
    return near


def domain_prototypes(x, x_test, labels, groups, weights, legacy=False, blocks=None, center=None):
    dim = x.shape[1]
    eye = np.eye(dim)
    residuals = np.zeros((dim, dim))
    means, priors = [], []
    group_weight = []
    clusters = 5 if legacy else REST_CLUSTERS
    for group in np.unique(groups):
        mask = groups == group
        a, b = x[mask], labels[mask]
        rest = b == 0
        assignment = np.zeros(len(a), dtype=int)
        assignment[~rest] = b[~rest] + clusters - 1
        if legacy:
            assignment[rest] = blocks[mask][rest]
        else:
            train_rest = rest & center[mask]
            ref = StandardScaler().fit(a[train_rest])
            classifier = KMeans(n_clusters=clusters, n_init=5, random_state=81)
            classifier.fit(ref.transform(a[train_rest]))
            assignment[rest] = classifier.predict(ref.transform(a[rest]))
        counts = np.bincount(assignment, minlength=clusters + 5)
        mu = np.zeros((clusters + 5, dim))
        np.add.at(mu, assignment, a)
        mu /= np.maximum(counts[:, None], 1)
        res = a - mu[assignment]
        group_mass = weights[mask].mean()
        residuals += (0.50 / len(np.unique(groups)) + 0.50 * group_mass) * (res.T @ res / len(a))
        group_weight.append(group_mass)
        means.append(mu)
        active = counts[:clusters] > 0
        priors.append(np.r_[active / (6 * max(active.sum(), 1)), np.full(5, 1 / 6)])
    trace = np.trace(residuals) / dim
    precision = solve(.65 * residuals + max(.35 * trace, 1e-7) * eye, eye, assume_a='pos')
    means = np.asarray(means)
    weights = np.asarray(group_weight)
    priors = np.asarray(priors)
    if legacy:
        pooled = np.average(means, axis=0, weights=weights)
        pooled_priors = np.average(priors, axis=0, weights=weights)
        score = x_test @ precision @ pooled.T - 0.5 * np.einsum('cd,de,ce->c', pooled, precision, pooled)
        return collapse(softmax(score + np.log(np.maximum(pooled_priors, 1e-15)), axis=1), clusters)
    score = np.einsum('nd,gcd->ngc', x_test @ precision, means, optimize=True)
    score -= 0.5 * np.einsum('gcd,de,gce->gc', means, precision, means, optimize=True)
    probs = collapse(softmax(score / 5 + np.log(np.maximum(priors, 1e-15)), axis=2), clusters)
    return np.average(probs, axis=1, weights=weights)


def collapse(p, clusters):
    return np.concatenate([p[..., :clusters].sum(axis=-1, keepdims=True), p[..., clusters:]], axis=-1)


def mix(*items):
    weights = np.array([item[1] for item in items])
    values = np.stack([np.log(np.clip(item[0], 1e-6, 1)) for item in items])
    return softmax(np.average(values, axis=0, weights=weights), axis=1)


def sample_balance(y, power):
    count = np.bincount(y)
    w = (np.maximum(count[y], 1) / count.max()) ** (-power)
    return w / w.mean()


def trees(x, y, w=None, seed=41, count=360):
    return ExtraTreesClassifier(n_estimators=count, max_features=.24, min_samples_leaf=3,
                                n_jobs=4, random_state=seed).fit(x, y, sample_weight=w)


def legacy_views(train, targets, allow, ix, sessions, d):
    picked = sessions[source_selection(d)]
    far = d.min() > 4.5
    x, query = (train.scaled, targets.scaled[ix]) if far else (train.x, targets.x[ix])
    near = allow & np.isin(train.file, picked)
    w = np.isin(train.file[allow], picked).astype(float) / len(picked)
    lda = domain_prototypes(x[allow], query, train.labels[allow], train.file[allow], w, legacy=True,
                            blocks=train.block[allow])
    sc = StandardScaler().fit(x[near])
    a, q = sc.transform(x[near]), sc.transform(query)
    y = train.labels[near]
    lr = LogisticRegression(C=.018, max_iter=500).fit(a, y).predict_proba(q)
    svm = SVC(C=1.3, probability=True, random_state=11).fit(a, y).predict_proba(q)
    rest_labels = np.where(y == 0, train.block[near], y + 4)
    et = ExtraTreesClassifier(n_estimators=300, max_features=.1, min_samples_leaf=3, n_jobs=4,
                              random_state=61).fit(a, rest_labels).predict_proba(q)
    return mix((lda, .6), (lr, .5), (svm, 1), (collapse(et, 5), 1.4))


def kernel_features(x, center):
    nn = len(x[0])
    result = np.zeros((nn, nn))
    for a in x:
        res = squareform(pdist(a, 'sqeuclidean')) / a.shape[1]
        scale = max(np.median(res[np.ix_(center, center)]), .001)
        result += np.exp(-res / scale) + np.exp(-3 * res / scale)
    return result / (2 * len(x))


def weighted_views(train, targets, allow, ix, sessions, d, d2):
    d_combined = .75 * d + .25 * d2
    is_close = d.min() < 4.5
    scale = 1.2 if is_close else 3.5
    dw = np.exp(-(d_combined - d_combined.min()) / scale)
    dw = dw / dw.sum()
    take = allow & (np.abs(train.offset) <= .31)
    selected = source_weights(train, take, sessions, dw)
    w = (.23 + .77 * selected) * sample_balance(train.labels[take], .66)
    x = np.column_stack([train.scaled, train.new])
    q = np.column_stack([targets.scaled[ix], targets.new[ix]])
    boundaries = np.cumsum([0, 360, train.scaled.shape[1] - 360, 324, 184, 68, 184, 68])
    cols = [slice(a, b) for a, b in zip(boundaries[:-1], boundaries[1:])]
    # The kernel is fitted on centre crops. Crops are retained for the tree and linear views.
    b = take & train.center
    s = source_weights(train, b, sessions, dw)
    linear_scale = StandardScaler().fit(x[take], sample_weight=w)
    scaled = np.clip(linear_scale.transform(np.vstack([x[b], q])), -7, 7)
    blocks = [scaled[:, sl] for sl in cols]
    k = kernel_features(blocks, np.arange(np.sum(b)))
    n = np.sum(b)
    model = SVC(C=3, probability=True, kernel='precomputed', random_state=12)
    model.fit(k[:n, :n], train.labels[b], sample_weight=(.3 + .7 * s) * sample_balance(train.labels[b], .7))
    kp = model.predict_proba(k[n:, :n])
    et = trees(x[take], train.labels[take], w, count=320).predict_proba(q)
    lr = LogisticRegression(C=.011, max_iter=350).fit(linear_scale.transform(x[take]), train.labels[take],
                                                      sample_weight=w).predict_proba(linear_scale.transform(q))
    # Rest prototypes are clustered from measured EMG/IMU in training windows.
    proto_x = np.column_stack([x[:, cols[0]] / np.sqrt(10), x[:, cols[2]] / 3])
    proto_q = np.column_stack([q[:, cols[0]] / np.sqrt(10), q[:, cols[2]] / 3])
    proto = domain_prototypes(proto_x[take], proto_q, train.labels[take], train.file[take],
                              dw[np.searchsorted(sessions, train.file[take])], center=train.center[take])
    return mix((kp, 1.3), (et, 1.6), (lr, .8), (proto, .55))


def smooth_prediction(p, feats, strength):
    if not strength or len(p) < 3:
        return p
    distance = squareform(pdist(feats, 'sqeuclidean'))
    np.fill_diagonal(distance, np.inf)
    # Local bandwidth with soft affinity; the graph only uses within-file sensor features.
    scale = np.partition(distance, min(5, len(p) - 2), axis=1)[:, min(5, len(p) - 2)]
    weights = np.exp(-2 * distance / np.sqrt(np.maximum(scale[:, None] * scale, 1e-12)))
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-10)
    return (1 - strength) * p + strength * weights @ p


class LiveModel:
    def __init__(self, tree, scale, linear):
        self.tree, self.scale, self.linear = tree, scale, linear

    @classmethod
    def fit(cls, train, allow):
        mask = allow & (np.abs(train.offset) <= .31)
        y = train.labels[mask]
        x = train.raw[mask]
        w = sample_balance(y, .75)
        scale = StandardScaler().fit(x)
        linear = LogisticRegression(C=.01, max_iter=420).fit(np.clip(scale.transform(x), -6, 6), y, sample_weight=w)
        return cls(trees(x, y, w, count=450), scale, linear)

    def predict_features(self, x):
        linear = self.linear.predict_proba(np.clip(self.scale.transform(x), -6, 6))
        return mix((self.tree.predict_proba(x), 2), (linear, 1))

    def predict_window(self, emg, imu, imu_new=None):
        c, r, h, z, m, i = extract(emg, imu, imu_new)
        x = individual_features([v[None].astype(float) for v in (c, r, z)],
                                [v[None].astype(float) for v in (h, m, i)])
        return str(CLASSES[self.predict_features(x)[0].argmax()])


def predict_recording(train, targets, allow, file, live, no_legacy=False, global_batch=None):
    ix = np.flatnonzero(targets.center & (targets.file == file))
    d, d2 = distances(train, targets, allow, file)
    sessions = np.unique(train.file[allow])
    old = None if no_legacy else legacy_views(train, targets, allow, ix, sessions, d)
    weighted = weighted_views(train, targets, allow, ix, sessions, d, d2)
    broad = live.predict_features(targets.raw[ix])
    broad_batch = global_batch.predict_proba(np.column_stack([targets.scaled[ix], targets.new[ix]]))
    # Nearer recordings give the weighted models more influence.
    general = float(np.clip((d.min() - 1.5) / 5, .04, .85))
    new = mix((weighted, 1), (broad_batch, general), (broad, general * .45))
    blended = new if old is None else mix((old, .80 if d.min() < 4.5 else .50), (new, 1))
    similarity = np.column_stack([targets.scaled[ix, :360], targets.new[ix, :324]])
    return ix, {'legacy': old, 'weighted': weighted, 'global_batch': broad_batch, 'live': broad,
                'new': new, 'blend': blended, 'smooth': smooth_prediction(blended, similarity, .30),
                'smooth_new': smooth_prediction(new, similarity, .30)}, float(d.min())


def fit_batch(train, allow):
    mask = allow & (np.abs(train.offset) <= .31)
    y = train.labels[mask]
    return trees(np.column_stack([train.scaled[mask], train.new[mask]]), y, sample_balance(y, .75), count=450)


def read_groups():
    with open(ROOT / 'cache' / 'groups.json') as f:
        return {int(k): group for k, group in json.load(f).items()}


def score_cv(predictions, labels, files):
    for name in predictions:
        p = predictions[name]
        if np.isnan(p).all():
            continue
        yhat = p.argmax(axis=1)
        per_file = [f1_score(labels[files == file], yhat[files == file], average='macro') for file in np.unique(files)]
        print(f'{name:14s} F1={f1_score(labels, yhat, average="macro"):.4f} mean-file={np.mean(per_file):.4f} '
              f'classes={np.round(f1_score(labels, yhat, average=None), 3)}', flush=True)


def run_cv(train, group, no_legacy=False):
    group_ids = read_groups()
    folds = {file: group_ids[file] if group else file for file in np.unique(train.file)}
    p = {nm: np.full((len(train.file), 6), np.nan) for nm in
         ('legacy', 'weighted', 'global_batch', 'live', 'new', 'blend', 'smooth', 'smooth_new')}
    near = np.full(len(train.file), np.nan)
    for fold in sorted(set(folds.values())):
        files = [file for file, value in folds.items() if value == fold]
        allow = ~np.isin(train.file, files)
        live = LiveModel.fit(train, allow)
        broad = fit_batch(train, allow)
        for file in files:
            ix, out, distance = predict_recording(train, train, allow, file, live, no_legacy, broad)
            for k, v in out.items():
                if v is not None:
                    p[k][ix] = v
            near[ix] = distance
            print(f'fold={fold:2d} file={file:2d} nearest={distance:.2f} '
                  + ' '.join(f'{k}:{f1_score(train.labels[ix], v.argmax(1), average="macro"):.3f}'
                             for k, v in out.items() if v is not None), flush=True)
    labels, files = train.labels[train.center], train.file[train.center]
    predictions = {k: v[train.center] for k, v in p.items()}
    score_cv(predictions, labels, files)
    kind = 'group' if group else 'session'
    np.savez(OUTPUT / f'cv_{kind}.npz', labels=labels, files=files, distance=near[train.center], **predictions)


def save_submission(ids, proba, name):
    sub = pd.read_csv(ROOT / 'sample_submission.csv')
    if len(sub) != len(ids) or set(ids) != set(sub.action_id) or not sub.action_id.is_unique:
        raise ValueError('Test action IDs and sample submission do not match one-to-one')
    if not np.isfinite(proba).all() or proba.shape != (len(ids), len(CLASSES)):
        raise ValueError('Expected one valid score for every action and class')
    sub['gesture'] = sub.action_id.map(dict(zip(ids, CLASSES[proba.argmax(axis=1)])))
    sub.to_csv(OUTPUT / f'{name}.csv', index=False)


def run_submit(train, no_legacy):
    test = Data('test')
    allow = np.ones(len(train.file), dtype=bool)
    live = LiveModel.fit(train, allow)
    broad = fit_batch(train, allow)
    # Store only fitted single-window estimators; the batch pipeline refits conditional views.
    joblib.dump((live.tree, live.scale, live.linear), OUTPUT / 'live_model.joblib', compress=3)
    p = {}
    for file in np.unique(test.file):
        ix, out, distance = predict_recording(train, test, allow, file, live, no_legacy, broad)
        for name, value in out.items():
            if value is not None:
                p.setdefault(name, np.full((len(test.file), 6), np.nan))[ix] = value
        print(f'file={file} windows={len(ix)} nearest={distance:.2f}', flush=True)
    np.savez(OUTPUT / 'test_probabilities.npz', action_id=test.ids, **p)
    for name in ('blend', 'smooth', 'smooth_new', 'live'):
        save_submission(test.ids, p[name], f'sub_aura_{name}')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=['submit', 'group', 'session'])
    cli.add_argument('--no-legacy', action='store_true')
    options = cli.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with threadpool_limits(1):
        train = Data('train')
        if options.mode == 'submit':
            run_submit(train, options.no_legacy)
        else:
            run_cv(train, options.mode == 'group', options.no_legacy)
    print(f'{perf_counter() - started:.1f} seconds', flush=True)


if __name__ == '__main__':
    main()
