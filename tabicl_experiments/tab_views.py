"""TabICLv2 views using robust cross-recording feature selection and signal-matched context."""

import argparse
import hashlib
from itertools import combinations
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from modal import ModalData
from model import CACHE, OUTPUT, Data, distances, read_groups, score_cv
from motion import prepare_input
from pretrained import CHECKPOINT, SHA256, TabICLClassifier

VIEWS = ('tab_stable', 'tab_matched', 'tab_hierarchy')


def spectrum_geometry(cov):
    """Summarize EMG cross-power with scalars invariant to electrode permutation."""
    cov = cov[:, (0, 1, 3, 4, 5, 6, 7, 8)].astype(float)
    power = np.maximum(1e-10, np.diagonal(cov, axis1=-2, axis2=-1))
    total = power.sum(axis=-1, keepdims=True)
    log_power = np.log(power)
    shape = np.log(np.maximum(1e-6, np.linalg.eigvalsh(cov / total[..., None])))
    corr = cov / np.sqrt(power[..., :, None] * power[..., None, :])
    iu = np.triu_indices(8, 1)
    corr_off_diagonal = np.clip(np.abs(corr[..., iu[0], iu[1]]), 0, 1)
    amplitude_center = log_power - log_power.mean(axis=-1, keepdims=True)
    frequency_center = log_power[:, :5] - log_power[:, :5].mean(axis=1, keepdims=True)
    vectors = (
        np.log(total), shape[..., (0, 2, 4, 6, 7)],
        np.quantile(corr_off_diagonal, [.20, .50, .80, .95], axis=-1).transpose(1, 2, 0),
        np.sort(amplitude_center, axis=-1), np.sort(frequency_center, axis=-1),
    )
    return np.column_stack([a.reshape(len(cov), -1) for a in vectors]).astype(np.float32)


def robust_file_scale(x, data):
    clean = np.empty(x.shape, dtype=np.float32)
    for file in np.unique(data.file):
        mask = data.file == file
        ref = x[mask & data.center]
        low, med, high = np.quantile(ref, [.1, .5, .9], axis=0)
        floor = np.maximum(0.12 * ref.std(axis=0), 1e-6)
        clean[mask] = np.arcsinh((x[mask] - med) / np.maximum((high - low) / 2.56, floor))
    return np.clip(clean, -6, 6)


def representations(data, split):
    modal = ModalData(data, split)
    motion = prepare_input(split)
    with np.load(CACHE) as stored:
        geometry = spectrum_geometry(stored[f'spectra_{split}'])
    emg = np.column_stack([data.scaled[:, :360], data.new[:, :324]])
    banks = (
        modal.emg_rank,
        modal.imu_rank,
        robust_file_scale(motion[:, :108], data),
        robust_file_scale(motion[:, 108:], data),
        robust_file_scale(geometry, data),
        robust_file_scale(emg, data),
        modal.imu,
        motion[:, :108],
    )
    return banks


def feature_reliability(x, y, files, row_weight):
    """Favor class contrasts that persist across training recordings."""
    labels = np.unique(y)
    loc, residual, mass = [], [], []
    for file in np.unique(files):
        rows = files == file
        if len(np.unique(y[rows])) < len(labels):
            continue
        groups = [x[rows & (y == label)] for label in labels]
        loc.append(np.stack([g.mean(axis=0) for g in groups]))
        residual.append(np.stack([g.var(axis=0) for g in groups]))
        mass.append(row_weight[rows].mean())
    if not mass:
        return x.var(axis=0)
    loc, residual, mass = np.asarray(loc), np.asarray(residual), np.asarray(mass)
    values = []
    for a, b in combinations(range(len(labels)), 2):
        delta = loc[:, a] - loc[:, b]
        mean = np.average(delta, weights=mass, axis=0)
        drift = np.average((delta - mean) ** 2, weights=mass, axis=0)
        within = np.average(.5 * (residual[:, a] + residual[:, b]), weights=mass, axis=0)
        values.append(np.abs(mean) / np.sqrt(.12 + .48 * within + .72 * drift))
    values = np.asarray(values)
    return .55 * np.max(values, axis=0) + .45 * np.sqrt((values ** 2).mean(axis=0))


def distinct_columns(x, score, width):
    candidates = np.argsort(score)[-max(width * 5, width):]
    options = x[:, candidates].astype(float)
    options -= options.mean(axis=0)
    options /= np.maximum(1e-7, np.linalg.norm(options, axis=0))
    corr = np.minimum(1, np.abs(options.T @ options)) ** 2
    importance = score[candidates].copy()
    similarity = np.zeros(len(candidates))
    chosen = []
    for _ in range(min(width, len(candidates))):
        i = int(np.argmax(importance * (1 - .86 * similarity)))
        chosen.append(candidates[i])
        importance[i] = -np.inf
        similarity = np.maximum(similarity, corr[i])
    return np.asarray(chosen)


def representation(x, y, files, weights, q, widths, use_pca):
    train, query = [], []
    for i, (left, right, width) in enumerate(zip(x, q, widths)):
        if not width:
            continue
        reliable = feature_reliability(left, y, files, weights)
        col = distinct_columns(left, reliable, width)
        train.append(left[:, col])
        query.append(right[:, col])
        if use_pca and i in (0, 3):
            short = PCA(n_components=5, svd_solver='randomized', random_state=8)
            train.append(short.fit_transform(left))
            query.append(short.transform(right))
    return np.column_stack(train), np.column_stack(query)


def context_samples(y, files, weights, limit, seed):
    """Sample labeled source classes and avoid over-representing long source recordings."""
    rng = np.random.default_rng(seed)
    selected = []
    for label in np.unique(y):
        ix = np.flatnonzero(y == label)
        _, inverse, count = np.unique(files[ix], return_inverse=True, return_counts=True)
        mass = weights[ix] / np.sqrt(count[inverse])
        selected.extend(rng.choice(ix, min(len(ix), limit), replace=False, p=mass / mass.sum()))
    rng.shuffle(selected)
    return np.asarray(selected)


def fit_context(x, y, files, weights, q, widths, use_pca, limit, estimators, seed):
    left, right = representation(x, y, files, weights, q, widths, use_pca)
    keep = context_samples(y, files, weights, limit, seed)
    norm = StandardScaler().fit(left[keep])
    estimator = TabICLClassifier(
        n_estimators=estimators, device='cpu', n_jobs=1, random_state=seed,
        batch_size=1, model_path=CHECKPOINT, allow_auto_download=False,
        feat_shuffle_method='shift', norm_methods=['none', 'power'], softmax_temperature=1.15,
    )
    estimator.fit(norm.transform(left[keep]), y[keep])
    return estimator.predict_proba(norm.transform(right))


def donor_weights(train, target, allow, file):
    raw, band = distances(train, target, allow, file)
    dissimilarity = .65 * raw + .35 * band
    scale = 1.4 if dissimilarity.min() < 4.5 else 3.4
    weight = softmax(-dissimilarity / scale)
    # The floor still admits some broad training context for imperfect matches.
    weight = .85 * weight + .15 / len(weight)
    sessions = np.unique(train.file[allow & train.center])
    return weight[np.searchsorted(sessions, train.file[allow & train.center])]


def imu_donor_weights(left, right, files):
    # Global source scales make raw IMU activity and orientation comparable.
    center = left.mean(axis=0)
    scale = np.maximum(1e-5, left.std(axis=0))
    left = np.clip((left - center) / scale, -7, 7)
    right = np.clip((right - center) / scale, -7, 7)
    target_low, target_mid, target_high = np.quantile(right, [.25, .50, .75], axis=0)
    distances = []
    sessions = np.unique(files)
    for file in sessions:
        low, med, high = np.quantile(left[files == file], [.25, .50, .75], axis=0)
        spread_error = ((high - low) - (target_high - target_low)) ** 2
        distances.append(np.mean((med - target_mid) ** 2 + .3 * spread_error))
    weight = .62 * softmax(-np.asarray(distances) / .45) + .38 / len(sessions)
    return weight[np.searchsorted(sessions, files)]


def imu_context(x, y, files, q, estimators):
    weight = imu_donor_weights(x[6], q[6], files)
    standardized, target = [], []
    for k in (1, 2, 6, 7):
        norm = StandardScaler().fit(x[k])
        standardized.append(np.clip(norm.transform(x[k]), -6, 6))
        target.append(np.clip(norm.transform(q[k]), -6, 6))
    return fit_context(standardized, y, files, weight, target, (15, 11, 12, 14),
                       True, 110, estimators, 351)


def load_backbone():
    from tabicl import InferenceConfig
    from tabicl._model.tabicl import TabICL

    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    model = TabICL(**checkpoint['config'])
    model.load_state_dict(checkpoint['state_dict'])
    config = InferenceConfig()
    config.update_from_dict({key: {'device': torch.device('cpu'), 'use_amp': False,
                                   'use_fa3': False, 'offload': False}
                             for key in ('COL_CONFIG', 'ROW_CONFIG', 'ICL_CONFIG')})
    return model.eval(), config


def retrieved_context(backbone, x, y, files, weights, q, estimators):
    widths = (11, 12, 9, 6, 8, 8)
    selected, target = representation(x, y, files, weights, q, widths, False)
    norm = StandardScaler().fit(selected)
    a = np.clip(norm.transform(selected), -5, 5).astype(np.float32)
    b = np.clip(norm.transform(target), -5, 5).astype(np.float32)
    d = cdist(b, a, 'sqeuclidean') / a.shape[1]
    # File-level donor affinity breaks near-ties in per-window signal similarity.
    d -= .16 * np.log(weights / weights.max())[None, :]
    out = np.zeros((len(b), 6), dtype=np.float64)
    model, config = backbone
    for seed in range(estimators):
        rng = np.random.default_rng(411 + seed)
        anchors = context_samples(y, files, np.sqrt(weights), 7, 929 + seed)
        d_without_anchors = d.copy()
        d_without_anchors[:, anchors] = np.inf
        local = np.argsort(d_without_anchors, axis=1, kind='stable')[:, :54]
        context = np.column_stack([np.tile(anchors, (len(b), 1)), local])
        order = rng.permutation(context.shape[1])
        context = context[:, order]
        cols = rng.permutation(a.shape[1])
        classes = rng.permutation(6)
        for start in range(0, len(b), 4):
            section = slice(start, start + 4)
            cx = context[section]
            rows = np.concatenate([a[cx], b[section, None]], axis=1)[..., cols]
            with torch.inference_mode():
                z = model(torch.from_numpy(np.ascontiguousarray(rows)),
                          torch.from_numpy(classes[y[cx]].astype(np.float32)),
                          embed_with_test=False, return_logits=True, inference_config=config).numpy()
            out[section] += np.take(z[:, 0], classes, axis=1)
    return softmax(out / (1.15 * estimators), axis=1)


def run(action, estimators, views):
    train = Data('train')
    if np.any(train.file == 23):
        raise ValueError('Rebuild Aura features with train_23 excluded before fitting')
    tr = representations(train, 'train')
    target = Data('test') if action == 'submit' else train
    te = representations(target, 'test') if action == 'submit' else tr
    groups = read_groups() if action == 'group' else {}
    fold = np.array([groups[file] if action == 'group' else file for file in target.file])
    widths = (18, 12, 12, 14, 14, 10)
    p = {nm: np.full((len(target.file), 6), np.nan) for nm in views}
    backbone = load_backbone() if 'tab_retrieved' in p else None
    special = {'tab_retrieved', 'tab_inertial'}.intersection(views)
    family = next(iter(special)) if len(views) == len(special) == 1 else 'tab_views'
    for k in np.unique(fold):
        begun = perf_counter()
        rows = target.center & (fold == k)
        allow = np.ones(len(train.file), dtype=bool) if action == 'submit' else ~np.isin(train.file, target.file[rows])
        selected = allow & train.center
        x = tuple(a[selected] for a in tr)
        y = train.labels[selected]
        files = train.file[selected]
        weights = np.ones(len(y))
        q = tuple(a[rows] for a in te)
        if 'tab_stable' in p:
            p['tab_stable'][rows] = fit_context(x, y, files, weights, q, widths,
                                               True, 110, estimators, 514)
        if 'tab_hierarchy' in p:
            active = y != 0
            move = fit_context(x, active.astype(int), files, weights, q,
                               (13, 12, 12, 10, 15, 5), False, 180, estimators, 929)
            conditional = fit_context(
                tuple(a[active] for a in x), y[active], files[active], weights[active], q,
                (16, 12, 12, 13, 11, 8), True, 100, estimators, 615,
            )
            p['tab_hierarchy'][rows] = np.column_stack([move[:, 0], move[:, 1, None] * conditional])
        if {'tab_matched', 'tab_retrieved', 'tab_inertial'}.intersection(p):
            for file in np.unique(target.file[rows]):
                local_rows = rows & (target.file == file)
                local_q = tuple(a[local_rows] for a in te)
                if 'tab_matched' in p or backbone is not None:
                    local_weight = donor_weights(train, target, allow, file)
                if 'tab_matched' in p:
                    p['tab_matched'][local_rows] = fit_context(
                        x, y, files, local_weight, local_q, (18, 12, 9, 12, 12, 9),
                        False, 92, estimators, 382,
                    )
                if backbone is not None:
                    p['tab_retrieved'][local_rows] = retrieved_context(
                        backbone, x, y, files, local_weight, local_q, estimators,
                    )
                if 'tab_inertial' in p:
                    p['tab_inertial'][local_rows] = imu_context(x, y, files, local_q, estimators)
        print(f'{action}, fold {k}, sessions {np.unique(target.file[rows]).tolist()}, {perf_counter() - begun:.1f} s', flush=True)
    if action == 'submit':
        np.savez(OUTPUT / f'test_{family}.npz', action_id=target.ids, **p)
        return
    result = {k: v[train.center] for k, v in p.items()}
    score_cv(result, train.labels[train.center], train.file[train.center])
    np.savez(OUTPUT / f'{family}_{action}.npz', labels=train.labels[train.center], files=train.file[train.center], **result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['submit', 'group', 'session'])
    parser.add_argument('--views', nargs='+', choices=(*VIEWS, 'tab_retrieved', 'tab_inertial'),
                        default=VIEWS)
    parser.add_argument('--estimators', type=int, default=2)
    opts = parser.parse_args()
    with CHECKPOINT.open('rb') as ckpt:
        if hashlib.file_digest(ckpt, 'sha256').hexdigest() != SHA256:
            raise ValueError('TabICLv2 checkpoint SHA-256 differs from the published release')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        run(opts.action, opts.estimators, opts.views)
