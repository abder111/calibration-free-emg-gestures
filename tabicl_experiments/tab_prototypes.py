"""TabICLv2 with gesture-prototype distances fitted on labeled source recordings."""

import argparse
import hashlib
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, softmax
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from cross_session_kernel import train_projection
from joint_dynamics import representations
from model import OUTPUT, Data, read_groups, score_cv
from pretrained import CHECKPOINT, SHA256, TabICLClassifier
from tab_views import context_samples


def similarity(train, query, source_indices, src_files):
    domain = []
    for a, b in ((train.fingerprint, query.fingerprint), (train.fingerprint_new, query.fingerprint_new)):
        raw = a[source_indices]
        scaler = StandardScaler().fit(raw)
        references = np.stack([np.median(raw[train.file[source_indices] == f], axis=0) for f in src_files])
        query_files = np.unique(query.file[query.center])
        targets = np.stack([np.median(b[(query.file == f) & query.center], axis=0) for f in query_files])
        da, db = [np.clip(scaler.transform(x), -6., 6.) for x in (references, targets)]
        domain.append((cdist(da, da) / np.sqrt(da.shape[1]), cdist(db, da) / np.sqrt(da.shape[1])))
    return query_files, .64 * domain[0][0] + .36 * domain[1][0], .64 * domain[0][1] + .36 * domain[1][1]


def angles(distance, discard_self):
    d = distance.copy()
    if discard_self:
        np.fill_diagonal(d, 1e5)
    nearest = np.min(d, axis=1)
    smoothing = np.where(nearest < .72, .22, .58)
    return softmax(-(d - nearest[:, None]) / smoothing[:, None], axis=1)


def summarize_distances(a, q, labels, files, source_files, row_affinity, target_affinity):
    prototype = np.stack([np.stack([a[(files == f) & (labels == y)].mean(0) for y in range(6)]) for f in source_files])
    v = prototype[np.searchsorted(source_files, files), labels]
    scale = np.maximum(np.sqrt(np.mean((a - v) ** 2, axis=0)), .6)
    def descriptor(x, weight):
        d = cdist(x / scale, (prototype / scale).reshape(-1, a.shape[1]), 'sqeuclidean')
        d = d.reshape(len(x), len(source_files), 6) / a.shape[1]
        expected = np.sum(weight[:, :, None] * d, axis=1)
        log_weight = np.full_like(weight, -np.inf)
        np.log(weight, where=weight > 0, out=log_weight)
        smooth_min = -.40 * logsumexp(log_weight[:, :, None] - d / .40, axis=1)
        return np.column_stack((smooth_min, expected - smooth_min))
    return descriptor(a, row_affinity), descriptor(q, target_affinity)


def infer(train, test, source_view, test_view, allow, file, estimators):
    source_index = np.flatnonzero(allow & train.center)
    rows = (test.file == file) & test.center
    y, f = train.labels[source_index], train.file[source_index]
    sources = np.unique(f)
    query_order, d, dt = similarity(train, test, source_index, sources)
    train_affinity = angles(d, True)[np.searchsorted(sources, f)]
    target_affinity = angles(dt, False)[np.searchsorted(query_order, file)]
    w = .80 * target_affinity + .20 / len(sources)
    sample_weights = w[np.searchsorted(sources, f)]
    train_blocks, test_blocks = [], []
    for i, (x, z) in enumerate(zip(source_view, test_view)):
        raw, compact = train_projection(x[source_index], y, f, z[rows])
        uv = summarize_distances(*compact, y, f, sources, train_affinity,
                                 np.repeat(target_affinity[None, :], np.count_nonzero(rows), axis=0))
        for dest, unit, direct in zip((train_blocks, test_blocks), uv, raw):
            dest.append(unit)
            if i < 2:
                dest.append(direct[:, :6])
    a, q = map(np.column_stack, (train_blocks, test_blocks))
    context = context_samples(y, f, sample_weights, 107, 469)
    scaler = StandardScaler().fit(a[context])
    model = TabICLClassifier(n_estimators=estimators, device='cpu', n_jobs=1, batch_size=1,
                             allow_auto_download=False, model_path=CHECKPOINT, random_state=851,
                             feat_shuffle_method='shift', norm_methods=['none','power'], softmax_temperature=1.15)
    model.fit(np.clip(scaler.transform(a[context]), -6, 6), y[context])
    return rows, model.predict_proba(np.clip(scaler.transform(q), -6, 6))


def run(action, estimators):
    train = Data('train')
    if 23 in train.file:
        raise ValueError('Rebuild training features with train_23 excluded')
    source_view, _ = representations(train, 'train')
    submit = action == 'submit'
    test = Data('test') if submit else train
    test_view = representations(test, 'test')[0] if submit else source_view
    groups = read_groups() if action == 'group' else {}
    scores = np.full((len(test.file), 6), np.nan)
    for file in np.unique(test.file):
        begun = perf_counter()
        if action == 'group':
            allow = np.array([groups[f] != groups[file] for f in train.file])
        elif action == 'session':
            allow = train.file != file
        else:
            allow = np.ones(len(train.file), dtype=bool)
        m, p = infer(train, test, source_view, test_view, allow, file, estimators)
        scores[m] = p
        print(f'{action}, file={file}, {perf_counter() - begun:.1f} seconds', flush=True)
    p = scores[test.center]
    if submit:
        np.savez(OUTPUT / 'test_tab_prototypes.npz', action_id=test.ids[test.center], tab_prototypes=p)
    else:
        y = train.labels[train.center]; files = train.file[train.center]
        score_cv({'tab_prototypes':p}, y, files)
        np.savez(OUTPUT / f'tab_prototypes_{action}.npz', labels=y, files=files, tab_prototypes=p)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['group', 'session', 'submit'])
    parser.add_argument('--estimators', type=int, default=2)
    args = parser.parse_args()
    with open(CHECKPOINT, 'rb') as ckpt:
        if hashlib.file_digest(ckpt,'sha256').hexdigest() != SHA256:
            raise ValueError('TabICLv2 checkpoint SHA-256 does not match the disclosed release')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        run(args.action, args.estimators)
