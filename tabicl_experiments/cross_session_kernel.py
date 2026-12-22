"""Learn transferable gesture directions on labeled source recordings, then classify by sensor kernels."""

import argparse
from itertools import combinations
from time import perf_counter

import numpy as np
from scipy.linalg import eigh, solve
from scipy.spatial.distance import cdist
from scipy.special import expit, softmax
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from modal import ModalData, normal_scores
from model import CACHE, OUTPUT, Data, distances, read_groups, sample_balance, score_cv, source_weights
from motion import prepare_input
from common import regularize


N_CLASSES = 6
VIEWS = ('electrode', 'activity', 'invariants', 'imu', 'mechanics')
PREDICTIONS = ('cross_kernel', 'cross_kernel_metric', 'cross_kernel_imu')
PAIR_PREDICTIONS = ('cross_kernel_pair', 'cross_kernel_pair_imu')


def sensor_blocks(data, split):
    signals = ModalData(data, split)
    derived_motion = prepare_input(split)[:, :108]
    with np.load(CACHE) as stored:
        spectra = stored[f'spectra_{split}'].astype(float)
    eigen = np.maximum(np.linalg.eigvalsh(regularize(spectra)), 1e-8)
    fraction = np.log(eigen / eigen.sum(axis=-1, keepdims=True)).reshape(len(eigen), -1)
    band_power = np.maximum(np.diagonal(spectra[:, :8], axis1=-2, axis2=-1), 1e-8)
    band_rel = np.log(band_power / band_power.sum(axis=1, keepdims=True))
    invariant = np.column_stack((fraction, np.sort(band_rel, axis=2).reshape(len(eigen), -1)))
    return {
        'electrode': signals.emg_rank[:, :684],
        'activity': signals.emg_rank[:, 684:],
        'invariants': normal_scores(invariant, data),
        'imu': signals.imu_rank,
        'mechanics': normal_scores(derived_motion, data),
    }, signals.imu


def train_contrasts(a, y, file):
    """Per-recording class contrasts and their uncertainty across source recordings."""
    means, variances, residuals = [], [], []
    for number in np.unique(file):
        selected = file == number
        current, labels = a[selected], y[selected]
        if len(np.unique(labels)) != N_CLASSES:
            raise ValueError(f'Training recording {number} is missing one or more classes')
        mu = np.array([current[labels == k].mean(axis=0) for k in range(N_CLASSES)])
        means.append(mu - mu.mean(axis=0, keepdims=True))
        variances.append(np.asarray([current[labels == k].var(axis=0) for k in range(N_CLASSES)]))
        residuals.append(current - mu[labels])
    return np.stack(means), np.stack(variances), np.concatenate(residuals)


def feature_reliability(contrasts, noise):
    signal = np.mean(contrasts, axis=0)
    file_shift = contrasts.var(axis=0)
    noise = noise.mean(axis=(0, 1))
    return np.mean(signal**2 / (.1 + .65 * file_shift + noise), axis=0)


def train_projection(x, y, file, query):
    contrasts, noise, _ = train_contrasts(x, y, file)
    selected = np.argsort(feature_reliability(contrasts, noise))[-23:]
    pca = PCA(n_components=24, random_state=30, svd_solver='randomized').fit(x)
    a = np.column_stack((x[:, selected], pca.transform(x)))
    b = np.column_stack((query[:, selected], pca.transform(query)))
    scaler = StandardScaler().fit(a)
    a, b = scaler.transform(a), scaler.transform(b)
    contrasts, _, residuals = train_contrasts(a, y, file)
    signal = contrasts.mean(axis=0)
    shift = (contrasts - signal).reshape(-1, a.shape[1])
    background = residuals.T @ residuals / len(residuals) + 1.25 * shift.T @ shift / len(shift)
    scale = np.trace(background) / len(background)
    s, v = eigh(.7 * background + .3 * scale * np.eye(len(background)))
    white = (v / np.sqrt(np.maximum(s, .01))) @ v.T
    _, _, directions = np.linalg.svd(signal @ white, full_matrices=False)
    basis = white @ directions[:N_CLASSES - 1].T
    z, q = a @ basis, b @ basis
    norm = StandardScaler().fit(z)
    return (a, b), (norm.transform(z), norm.transform(q))


def pair_kernel(train, query):
    a, b = np.asarray(train, dtype=float), np.asarray(query, dtype=float)
    sub = a[::max(1, len(a) // 230)]
    scale = max(.01, np.median(cdist(sub, sub, 'sqeuclidean')))
    within = cdist(a, a, 'sqeuclidean') / scale
    transfer = cdist(b, a, 'sqeuclidean') / scale
    return tuple(.52 * np.exp(-x) + .48 * np.exp(-2.8 * x) for x in (within, transfer))


def combine_kernels(kernels, weights):
    weights = np.asarray(weights) / np.sum(weights)
    return tuple(sum(w * k[i] for w, k in zip(weights, kernels)) for i in range(2))


def predict_kernel(kernels, y, weights, ridge):
    train, query = kernels
    kd = train.copy()
    kd.flat[::len(kd) + 1] += ridge / np.clip(weights, .06, 30.)
    labels = np.eye(N_CLASSES)[y]
    coeff = solve(kd, labels, assume_a='pos')
    return softmax(query @ coeff * 5.5, axis=1)


def motion_distance(x, test, source_mask, target_mask, source_files, files):
    scale = np.maximum(np.std(x[source_mask], axis=0), 1e-5)
    def fingerprint(a):
        q = np.quantile(np.clip(a / scale, -15., 15.), [.15, .5, .85], axis=0)
        return q[1], q[2] - q[0]
    median, span = fingerprint(test[target_mask])
    center, spread = zip(*(fingerprint(x[source_mask & (files == no)]) for no in source_files))
    d = np.mean(np.abs(np.stack(center) - median), axis=1)
    return d + .27 * np.mean(np.abs(np.stack(spread) - span), axis=1)


def contrast_reliability(projected, labels, files):
    per_source, variances, _ = train_contrasts(projected, labels, files)
    estimates = []
    for a, b in combinations(range(N_CLASSES), 2):
        means = per_source[:, a] - per_source[:, b]
        noise = means.var(axis=0) + .5 * (variances[:, a] + variances[:, b]).mean(axis=0)
        estimates.append(np.mean(means.mean(axis=0)**2 / (noise + .25)))
    return estimates


def coupled_probabilities(binary):
    diagonal = np.sum(binary**2, axis=1)
    q = -binary * np.swapaxes(binary, 1, 2)
    diag_indices = np.arange(N_CLASSES)
    q[:, diag_indices, diag_indices] = diagonal + 1e-6
    p = np.linalg.solve(q, np.ones((len(q), N_CLASSES, 1)))[:, :, 0]
    p = np.maximum(p, 1e-9)
    return p / p.sum(axis=1, keepdims=True)


def fit_pairs(raw, learned, reliability, modalities, labels, row_weight):
    n_query = raw[0][1].shape[0]
    binary = np.zeros((n_query, N_CLASSES, N_CLASSES))
    for idx, (a, b) in enumerate(combinations(range(N_CLASSES), 2)):
        keep = np.flatnonzero((labels == a) | (labels == b))
        train_labels = labels[keep]
        signs = 2 * (train_labels == a) - 1
        weight = row_weight[keep] * sample_balance(train_labels, .9)
        pair_weights = modalities * np.sqrt(reliability[:, idx] + .10)
        pair_weights = np.r_[pair_weights * .55, pair_weights * .45]
        pair_weights /= pair_weights.sum()
        train = sum(w * k[0][np.ix_(keep, keep)] for w, k in zip(pair_weights, [*raw, *learned]) if w > 0)
        test = sum(w * k[1][:, keep] for w, k in zip(pair_weights, [*raw, *learned]) if w > 0)
        train.flat[::len(train) + 1] += .57 / np.clip(weight, .06, 30.)
        coeff = solve(train, signs, assume_a='pos')
        binary[:, a, b] = expit(test @ coeff * 3.1)
        binary[:, b, a] = 1. - binary[:, a, b]
    return coupled_probabilities(binary)


def infer(train, target, x, q, train_imu, target_imu, allowed, number, pair):
    take = allowed & train.center
    current = (target.file == number) & target.center
    devices = np.unique(train.file[take])
    y, f = train.labels[take], train.file[take]
    cov, spectral = distances(train, target, allowed, number)
    d_emg = .60 * cov + .40 * spectral
    d_imu = motion_distance(train_imu, target_imu, take, current, devices, train.file)
    near = np.clip((7. - cov.min()) / 5., 0, 1)
    w_emg = softmax(-d_emg / (1.25 * near + 3.3 * (1.-near)))
    w_imu = softmax(-d_imu / .23)
    weighted = source_weights(train, take, devices, .62 * w_emg + .38 * w_imu)
    balanced = sample_balance(y, .72)
    w = (.26 + .74 * weighted) * balanced
    local_imu = (.40 + .60 * source_weights(train, take, devices, w_imu)) * balanced
    raw, learned, reliability = [], [], []
    for nm in VIEWS:
        xa, xq = x[nm][take], q[nm][current]
        raw_axes, directed = train_projection(xa, y, f, xq)
        raw.append(pair_kernel(*raw_axes))
        learned.append(pair_kernel(*directed))
        if pair:
            reliability.append(contrast_reliability(directed[0], y, f))
    modalities = np.array([.22, .21, .08, .27, .22]) + near * np.array([.13, .08, -.015, -.11, -.085])
    if pair:
        reliability = np.asarray(reliability)
        return current, {
            'cross_kernel_pair': fit_pairs(raw, learned, reliability, modalities, y, .26 + .74 * weighted),
            'cross_kernel_pair_imu': fit_pairs(raw, learned, reliability, [0., 0., 0., .54, .46], y,
                                               .40 + .60 * source_weights(train, take, devices, w_imu)),
        }
    mixed = combine_kernels([*raw, *learned], np.r_[modalities * .72, modalities * .28])
    metric = combine_kernels([*raw, *learned], np.r_[modalities * .38, modalities * .62])
    motion = combine_kernels([raw[3], raw[4], learned[3], learned[4]], [.24, .24, .26, .26])
    return current, {
        'cross_kernel': predict_kernel(mixed, y, w, .46),
        'cross_kernel_metric': predict_kernel(metric, y, w, .68),
        'cross_kernel_imu': predict_kernel(motion, y, local_imu, .50),
    }


def run(action, train, x, imu, pair):
    target = Data('test') if action == 'submit' else train
    q, target_imu = sensor_blocks(target, 'test') if action == 'submit' else (x, imu)
    groups = read_groups() if action == 'group' else {}
    keys = PAIR_PREDICTIONS if pair else PREDICTIONS
    scores = {nm: np.full((len(target.file), N_CLASSES), np.nan) for nm in keys}
    for number in np.unique(target.file):
        start = perf_counter()
        allowed = np.ones(len(train.file), dtype=bool)
        if action == 'group':
            allowed = np.asarray([groups[f] != groups[number] for f in train.file])
        elif action == 'session':
            allowed = train.file != number
        current, expected = infer(train, target, x, q, imu, target_imu, allowed, number, pair)
        for name, result in expected.items():
            scores[name][current] = result
        print(f'{action}, file={number}, {perf_counter() - start:.2f} seconds', flush=True)
    rows = target.center
    scores = {name: p[rows] for name, p in scores.items()}
    suffix = 'cross_session_kernel_pair' if pair else 'cross_session_kernel'
    if action == 'submit':
        np.savez(OUTPUT / f'test_{suffix}.npz', action_id=target.ids, **scores)
    else:
        score_cv(scores, train.labels[rows], train.file[rows])
        np.savez(OUTPUT / f'{suffix}_{action}.npz', labels=train.labels[rows], files=train.file[rows], **scores)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', nargs='+', choices=['group', 'session', 'submit'])
    cli.add_argument('--pair', action='store_true', help='Use separately fitted pairwise gesture scores')
    args = cli.parse_args()
    start = perf_counter()
    with threadpool_limits(1):
        data = Data('train')
        if 23 in data.file:
            raise ValueError('Training cache includes prohibited overlapping recording 23')
        blocks, imu = sensor_blocks(data, 'train')
        for action in args.action:
            run(action, data, blocks, imu, args.pair)
    print(f'{perf_counter() - start:.1f} seconds', flush=True)
