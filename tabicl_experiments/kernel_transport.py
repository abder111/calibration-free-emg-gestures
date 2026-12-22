"""Sensor-only distribution matching of training recordings for kernel classification."""

import argparse
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from cross_session_kernel import combine_kernels, pair_kernel, predict_kernel, train_projection
from joint_dynamics import representations as dynamics_representations
from model import OUTPUT, Data, distances, read_groups, sample_balance, score_cv, source_weights


NAMES = ('transport_joint', 'transport_motion')


def align_recording(a, power):
    """Shrink and partly whiten sensor covariance in the projected feature space."""
    location = np.mean(a, axis=0)
    z = a - location
    scatter = z.T @ z / len(z)
    diag = np.maximum(np.diag(scatter), .05)
    shrink = .48 * scatter + .27 * np.diag(diag) + .25 * np.eye(a.shape[1])
    value, vector = eigh(shrink)
    whitener = (vector * value ** (-power / 2)) @ vector.T
    return (a - .38 * location) @ whitener


def feature_kernels(x, query, selected, groups):
    y_axis, files = selected
    known, adapted = train_projection(x, y_axis, files, query)
    normal = pair_kernel(*known)
    projected_a, projected_b = adapted
    projected_a = projected_a.copy()
    for group in groups:
        m = files == group
        projected_a[m] = align_recording(projected_a[m], .65)
    aligned = pair_kernel(projected_a, align_recording(projected_b, .65))
    return normal, aligned


def distribution_kernel(a, b, groups):
    scaler = StandardScaler().fit(a)
    a, b = [np.clip(scaler.transform(x), -5, 5) for x in (a, b)]
    scale = max(np.median(pdist(a[::5], 'sqeuclidean')), .01)
    train, query = [cdist(x, a, 'sqeuclidean') / scale for x in (a, b)]
    k = lambda d: .55 * np.exp(-.65 * d) + .45 * np.exp(-1.75 * d)
    return groups.T @ k(train) @ groups, k(query).mean(0) @ groups


def source_matching(train, target, take, m, source, prior, train_raw, query_raw, motion_only):
    membership = (train.file[take, None] == source[None])
    groups = membership / membership.sum(axis=0)
    raw_a, raw_b = [train_raw[take]], [query_raw[m]]
    if not motion_only:
        raw_a += [train.fingerprint[take], train.fingerprint_new[take]]
        raw_b += [target.fingerprint[m], target.fingerprint_new[m]]
    pieces = [distribution_kernel(a, b, groups) for a, b in zip(raw_a, raw_b)]
    gram, mean = [np.mean([p[i] for p in pieces], axis=0) for i in range(2)]
    uniform = np.full(len(source), 1 / len(source))
    # Optimization weights entire training recordings according to their input distributions.
    reg = .045 if motion_only else .065
    gram = gram + reg * np.eye(len(source))
    objective = lambda w: (.5 * w @ gram @ w - (mean + reg * prior) @ w, gram @ w - mean - reg * prior)
    bounds = [(0., .72)] * len(source)
    constrain = {'type':'eq', 'fun':lambda w: w.sum() - 1., 'jac':lambda w: np.ones(len(w))}
    result = minimize(objective, uniform, jac=True, method='SLSQP', bounds=bounds, constraints=constrain,
                      options={'maxiter':80, 'ftol':1e-10})
    weight = result.x if result.success else prior
    return .70 * weight + .21 * prior + .09 * uniform


def target(train, target, x, q, train_raw, query_raw, allowed, file):
    take = train.center & allowed
    m = target.center & (target.file == file)
    sources = np.unique(train.file[take])
    y = train.labels[take]
    near, new = distances(train, target, allowed, file)
    prior = softmax(-(.65 * near + .35 * new) / (1.3 if near.min() < 4.5 else 3.2))
    weights = [source_matching(train, target, take, m, sources, prior, train_raw, query_raw, imu)
               for imu in (False, True)]
    kernels = [feature_kernels(a[take], b[m], (y, train.file[take]), sources) for a, b in zip(x, q)]
    raw, aligned = zip(*kernels)
    all_weights = np.array([.30, .30, .21, .19]) if near.min() >= 4.5 else np.array([.24, .24, .29, .23])
    motion_weights = np.array([.50, .50, 0, 0])
    selected = [combine_kernels([*raw, *aligned], np.r_[mass * .53, mass * .47]) for mass in (all_weights, motion_weights)]
    result = {}
    for name, k, weight in zip(NAMES, selected, weights):
        class_weight = sample_balance(y, .8)
        recording_weight = source_weights(train, take, sources, weight)
        result[name] = predict_kernel(k, y, class_weight * (.30 + .70 * recording_weight), .45)
    return m, result


def run(action, train, x, raw):
    test = Data('test') if action == 'submit' else train
    q, raw_q = dynamics_representations(test, 'test') if action == 'submit' else (x, raw)
    files = read_groups() if action == 'group' else {}
    p = {nm: np.full((len(test.file), 6), np.nan) for nm in NAMES}
    for file in np.unique(test.file):
        if action == 'group':
            allowed = np.asarray([files[s] != files[file] for s in train.file])
        elif action == 'session':
            allowed = train.file != file
        else:
            allowed = np.ones(len(train.file), dtype=bool)
        m, out = target(train, test, x, q, raw, raw_q, allowed, file)
        for name, value in out.items():
            p[name][m] = value
    p = {name: v[test.center] for name, v in p.items()}
    if action == 'submit':
        np.savez(OUTPUT / 'test_kernel_transport.npz', action_id=test.ids[test.center], **p)
    else:
        y = train.labels[train.center]; groups = train.file[train.center]
        score_cv(p, y, groups)
        np.savez(OUTPUT / f'kernel_transport_{action}.npz', labels=y, files=groups, **p)
    print(action, 'done', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', nargs='+', choices=['group', 'session', 'submit'])
    start = perf_counter()
    with threadpool_limits(1):
        train = Data('train')
        if 23 in train.file:
            raise ValueError('Rebuild training features with train_23 excluded')
        views, imu = dynamics_representations(train, 'train')
        for action in p.parse_args().action:
            run(action, train, views, imu)
    print(f'{perf_counter() - start:.1f} seconds', flush=True)
