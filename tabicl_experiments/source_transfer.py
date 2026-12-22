"""Learn which sensor-similar training recordings transfer well, using labeled training pairs."""

import argparse
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from modal import ModalData, normal_scores
from model import CACHE, OUTPUT, Data, read_groups, sample_balance, score_cv
from motion import prepare_input
from common import logm, regularize

FAMILIES = ('muscle', 'motion', 'fusion')
CLASSES = np.arange(6)


@dataclass
class SignalViews:
    windows: list
    signatures: list


def compact_moments(x):
    quantiles = np.quantile(x, [.18, .5, .82], axis=0)
    return quantiles[1], quantiles[2] - quantiles[0]


def signature_blocks(rows, data):
    groups = [rows[data.center & (data.file == f)] for f in np.unique(data.file)]
    location, spread = zip(*(compact_moments(a) for a in groups))
    return [np.asarray(location), np.asarray(spread)]


def views(data, split):
    signals = ModalData(data, split)
    mechanics = prepare_input(split)[:, :108]
    relative_mechanics = normal_scores(mechanics, data)
    imu = np.column_stack((signals.imu_rank, relative_mechanics * .9))
    emg = np.column_stack((signals.emg_rank, data.scaled[:, :360] * 2.0))
    joint = np.column_stack((emg[:, :360], imu * 1.65, signals.emg_rank[:, -184:] * .7))
    with np.load(CACHE) as stored:
        cov = stored[f'classic_{split}']
        hand = stored[f'hand_{split}']
    energy = np.log(np.maximum(np.diagonal(cov, axis1=-2, axis2=-1).reshape(len(cov), -1), 1e-8))
    signatures = []
    for x in (data.fingerprint, data.fingerprint_new, energy, hand[:, :120], signals.imu, mechanics[:, :50]):
        signatures.extend(signature_blocks(x, data))
    return SignalViews([emg, imu, joint], signatures)


def fit_source(x, y, tr, query):
    balance = sample_balance(y[tr], .60)
    scaler = StandardScaler().fit(x[tr], sample_weight=balance)
    train, query = [np.clip(scaler.transform(a), -5.0, 5.0) for a in (x[tr], query)]
    linear = LogisticRegression(C=.018, max_iter=230).fit(train, y[tr], sample_weight=balance)
    lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto', priors=np.full(6, 1 / 6)).fit(train, y[tr])
    forest = ExtraTreesClassifier(n_estimators=140, max_features=.2, min_samples_leaf=2,
                                  random_state=619, n_jobs=1).fit(train, y[tr], sample_weight=balance)
    p = .46 * linear.predict_proba(query) + .42 * forest.predict_proba(query) + .12 * lda.predict_proba(query)
    return p


def fit_bank(train, tr_view, test, test_view):
    files = np.unique(train.file)
    q = [x[train.center] for x in tr_view.windows]
    if test is not train:
        q = [np.vstack((a, b[test.center])) for a, b in zip(q, test_view.windows)]
    bank = np.zeros((len(files), len(FAMILIES), len(q[0]), 6))
    for i, file in enumerate(files):
        tr = (train.file == file) & (np.abs(train.offset) <= .16)
        for k, x in enumerate(tr_view.windows):
            bank[i, k] = fit_source(x, train.labels, tr, q[k])
        if (i + 1) % 6 == 0:
            print(f'Trained {i + 1}/{len(files)} source recordings', flush=True)
    return bank


def utilities(train, bank):
    labels, sessions = train.labels[train.center], train.file[train.center]
    sources = np.unique(sessions)
    scores = np.zeros((len(sources), len(sources), len(FAMILIES)))
    for j, target in enumerate(sources):
        m = sessions == target
        y = labels[m]
        w = sample_balance(y, 1.)
        for i in range(len(sources)):
            for k in range(len(FAMILIES)):
                p = bank[i, k, :len(labels)][m]
                f1 = f1_score(y, p.argmax(1), average='macro', labels=CLASSES, zero_division=0)
                confidence = np.average(p[np.arange(len(y)), y], weights=w)
                scores[i, j, k] = .72 * f1 + .28 * confidence
    return scores


def domain_features(reference, target, allow):
    d = []
    for a, b in zip(reference, target):
        scale = StandardScaler().fit(a[allow])
        sa, sb = [np.clip(scale.transform(x), -6., 6.) for x in (a, b)]
        distance = cdist(sa, sb, metric='euclidean') / np.sqrt(a.shape[1])
        d.append(distance)
    d = np.stack(d, axis=-1)
    return np.concatenate([d, np.log(.12 + d), 1. / (.4 + d)], axis=-1)


def train_gate(features, transfer, allowed):
    sources = np.flatnonzero(allowed)
    i, j = np.meshgrid(sources, sources, indexing='ij')
    known = i != j
    i, j = i[known], j[known]
    x = features[i, j]
    scale = StandardScaler().fit(x)
    gate = Ridge(alpha=24.).fit(scale.transform(x), transfer[i, j])
    return scale, gate


def infer(bank, features, training_features, transfer, allowed, file):
    scaler, gate = train_gate(training_features, transfer, allowed)
    values = features[allowed, file]
    quality = np.clip(gate.predict(scaler.transform(values)), .04, .98)
    emg_dist = values[:, :8].mean(1)
    imu_dist = values[:, 8:12].mean(1)
    direct = -np.column_stack((emg_dist, imu_dist, .65 * emg_dist + .35 * imu_dist))
    w = softmax(quality / .115 + .90 * direct, axis=0)
    by_view = np.einsum('sk,sknc->knc', w, bank[allowed], optimize=True)
    joint = softmax((quality / .12 + .45 * direct).ravel()).reshape(quality.shape)
    learned = np.einsum('sk,sknc->nc', joint, bank[allowed], optimize=True)
    return {f'transfer_{k}': p for k, p in zip(FAMILIES, by_view)} | {'transfer_learned': learned}


def run(actions):
    train = Data('train')
    tr_view = views(train, 'train')
    if 'submit' in actions:
        test = Data('test')
        test_view = views(test, 'test')
    else:
        test, test_view = train, tr_view
    source_files = np.unique(train.file)
    groups = read_groups() if 'group' in actions else {}
    source_keys = np.array([groups.get(file, file) for file in source_files])
    train_len = np.count_nonzero(train.center)
    bank = fit_bank(train, tr_view, test, test_view)
    transfer_scores = utilities(train, bank)
    keys = [f'transfer_{k}' for k in FAMILIES] + ['transfer_learned']
    for action in actions:
        submit = action == 'submit'
        target = test if submit else train
        assigned = target.file[target.center]
        mask_offset = train_len if submit else 0
        probabilities = {k: np.zeros((len(assigned), 6)) for k in keys}
        fingerprints = test_view.signatures if submit else tr_view.signatures
        for i, file in enumerate(np.unique(assigned)):
            if submit:
                allowed = np.ones(len(source_files), dtype=bool)
            elif action == 'group':
                allowed = source_keys != source_keys[i]
            else:
                allowed = source_files != file
            distance = domain_features(tr_view.signatures, fingerprints, allowed)
            training_distance = domain_features(tr_view.signatures, tr_view.signatures, allowed) if submit else distance
            m = assigned == file
            selected = bank[:, :, mask_offset:mask_offset + len(assigned)][:, :, m]
            out = infer(selected, distance, training_distance, transfer_scores, allowed, i)
            for k in probabilities:
                probabilities[k][m] = out[k]
        if submit:
            np.savez(OUTPUT / 'test_source_transfer.npz', action_id=test.ids[test.center], **probabilities)
        else:
            labels = train.labels[train.center]
            score_cv(probabilities, labels, assigned)
            np.savez(OUTPUT / f'source_transfer_{action}.npz', labels=labels, files=assigned, **probabilities)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', nargs='+', choices=['group', 'session', 'submit'])
    options = p.parse_args()
    started = perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        run(options.action)
    print(f'{perf_counter() - started:.1f} seconds', flush=True)
