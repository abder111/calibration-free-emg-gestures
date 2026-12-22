"""Signal classifiers for the recurring gesture confusions observed in training-only validation."""

import argparse
from time import perf_counter

import numpy as np
from lightgbm import LGBMClassifier
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from modal import ModalData, normal_scores
from model import OUTPUT, Data, distances, read_groups, sample_balance, source_weights
from motion import prepare_input

PAIRS = ((0, 4), (3, 5), (0, 3))


def representations(data, split):
    signals = ModalData(data, split)
    mechanical = prepare_input(split)[:, :108]
    relative_mechanics = normal_scores(mechanical, data)
    emg = np.column_stack((signals.emg_rank, data.scaled[:, :360] * 2.5))
    imu = np.column_stack((signals.imu_rank, relative_mechanics))
    absolute_motion = np.column_stack((signals.imu, mechanical))
    return emg, imu, absolute_motion


def feature_evidence(a, y, files):
    labels = [False, True]
    comparable = np.array([f for f in np.unique(files) if len(np.unique(y[files == f])) == 2])
    means = np.asarray([[a[(files == f) & (y == c)].mean(0) for c in labels] for f in comparable])
    sd = np.maximum(np.std(a, axis=0), 1e-5)
    contrast = (means[:, 1] - means[:, 0]) / sd
    return contrast, comparable


def selected_columns(contrast, source_importance, width):
    effect = np.average(contrast, axis=0, weights=source_importance)
    residual = np.average((contrast - effect) ** 2, axis=0, weights=source_importance)
    score = np.abs(effect) / np.sqrt(.4 + residual)
    return np.argsort(score, kind='stable')[-width:]


def fit_pair(views, query, y, files, sessions, importance, weights):
    a, q = [], []
    for x, z, width in zip(views, query, (55, 55, 28)):
        contrast, comparable = feature_evidence(x, y, files)
        cols = selected_columns(contrast, importance[np.searchsorted(sessions, comparable)], width)
        a.append(x[:, cols])
        q.append(z[:, cols])
    a = np.column_stack(a)
    q = np.column_stack(q)
    s = StandardScaler().fit(a, sample_weight=weights)
    lr = LogisticRegression(C=.036, max_iter=300).fit(s.transform(a), y, sample_weight=weights)
    forest = LGBMClassifier(n_estimators=130, num_leaves=12, max_depth=5, min_child_samples=15,
                           learning_rate=.045, reg_lambda=2.5, colsample_bytree=.76, n_jobs=1,
                           verbosity=-1, random_state=675).fit(a, y, sample_weight=weights)
    return np.column_stack((lr.predict_proba(s.transform(q))[:, 1], forest.predict_proba(q)[:, 1]))


def predict(train, target, train_views, target_views, allow, file):
    sessions = np.unique(train.file[allow])
    a, b = distances(train, target, allow, file)
    d = .76 * a + .24 * b
    quality = softmax(-d / (1.3 if a.min() < 4.5 else 3.3))
    quality = .28 / len(sessions) + .72 * quality
    m = target.center & (target.file == file)
    pred = []
    for first, second in PAIRS:
        where = allow & (np.abs(train.offset) <= .16) & np.isin(train.labels, [first, second])
        labels = train.labels[where] == second
        weights = source_weights(train, where, sessions, quality) * sample_balance(labels.astype(int), .85)
        out = fit_pair([x[where] for x in train_views], [x[m] for x in target_views], labels,
                       train.file[where], sessions, quality, weights)
        pred.append(out)
    return m, np.stack(pred, axis=1)


def run(actions):
    train = Data('train')
    tr = representations(train, 'train')
    groups = read_groups() if 'group' in actions else {}
    for action in actions:
        submit = action == 'submit'
        target = Data('test') if submit else train
        q = representations(target, 'test') if submit else tr
        p = np.full((len(target.file), len(PAIRS), 2), np.nan)
        for file in np.unique(target.file):
            if action == 'group':
                allowed = np.array([groups[f] != groups[file] for f in train.file])
            elif action == 'session':
                allowed = train.file != file
            else:
                allowed = np.ones(len(train.file), dtype=bool)
            m, p_m = predict(train, target, tr, q, allowed, file)
            p[m] = p_m
        p = p[target.center]
        if submit:
            np.savez(OUTPUT / 'test_pair_specialists.npz', action_id=target.ids[target.center], pairs=PAIRS, scores=p)
        else:
            y, files = train.labels[train.center], train.file[train.center]
            for i, (a, b) in enumerate(PAIRS):
                relevant = np.isin(y, [a, b])
                auc = [roc_auc_score(y[relevant] == b, p[relevant, i, j]) for j in range(p.shape[-1])]
                print(f'{action}, {a} versus {b}: logistic AUC {auc[0]:.4f}, boosted AUC {auc[1]:.4f}', flush=True)
            np.savez(OUTPUT / f'pair_specialists_{action}.npz', labels=y, files=files, pairs=PAIRS, scores=p)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='+', choices=['group', 'session', 'submit'])
    start = perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        run(parser.parse_args().action)
    print(f'{perf_counter() - start:.1f} seconds', flush=True)
