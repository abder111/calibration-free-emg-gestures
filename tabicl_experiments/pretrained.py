"""Optional, local TabICLv2 evaluation on Aura sensor features."""

import argparse
import hashlib
import sys
from time import perf_counter

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from modal import ModalData, normal_scores
from model import OUTPUT, ROOT, Data, distances, mix, read_groups, score_cv
from motion import prepare_input

sys.path.append(str(ROOT / 'cache' / 'aura_tabicl_deps'))
from tabicl import TabICLClassifier

CHECKPOINT = ROOT / 'cache' / 'aura_tabicl_v2.ckpt'
SHA256 = 'bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0'


def representations(data, split):
    m = ModalData(data, split)
    x = prepare_input(split)
    ranked = normal_scores(x, data)
    return (m.emg_rank, m.imu_rank, ranked[:, :108], ranked[:, 108:])


def chosen_columns(x, y, width):
    score, _ = f_classif(x, y)
    score = np.nan_to_num(score, nan=0.0, posinf=0.0)
    return np.argsort(score)[-width:]


def representation(x, y, q, variant):
    train, query = [], []
    for i, (a, b) in enumerate(zip(x, q)):
        width = (28, 17, 15, 20)[i] if variant == 'wide' else (24, 12, 12, 16)[i]
        col = chosen_columns(a, y, width)
        train.append(a[:, col])
        query.append(b[:, col])
        # Broad principal directions complement the individually separating channels.
        if i in (0, 3):
            transformer = PCA(n_components=10 if i == 0 else 6, svd_solver='randomized', random_state=8)
            train.append(transformer.fit_transform(a))
            query.append(transformer.transform(b))
    return np.column_stack(train), np.column_stack(query)


def context_samples(y, seed, limit):
    rng = np.random.default_rng(seed)
    pieces = []
    for label in np.unique(y):
        rows = np.flatnonzero(y == label)
        top = min(len(rows), int(1.45 * limit) if label == 0 else limit)
        pieces.append(rng.choice(rows, top, replace=False))
    return np.sort(np.concatenate(pieces))


def classification(x, y, q, variant, estimators):
    train, query = representation(x, y, q, variant)
    idx = context_samples(y, 88, 125 if variant == 'wide' else 88)
    normalizer = StandardScaler().fit(train[idx])
    train, query = normalizer.transform(train[idx]), normalizer.transform(query)
    clf = TabICLClassifier(n_estimators=estimators, device='cpu', n_jobs=2, random_state=272,
                           batch_size=1, model_path=CHECKPOINT, allow_auto_download=False,
                           feat_shuffle_method='shift', norm_methods=['none', 'power'], softmax_temperature=1.2)
    return clf.fit(train, y[idx]).predict_proba(query)


def run(action, estimators):
    data = Data('train')
    x = representations(data, 'train')
    groups = read_groups() if action == 'group' else {}
    target = Data('test') if action == 'submit' else data
    z = representations(target, 'test') if action == 'submit' else x
    keys = np.array([groups[s] if action == 'group' else s for s in target.file])
    p = {nm: np.full((len(target.file), 6), np.nan) for nm in ('tab_all', 'tab_local', 'tab_pooled')}
    for fold in np.unique(keys):
        clock = perf_counter()
        allowed = np.ones(len(data.file), dtype=bool) if action == 'submit' else ~np.isin(data.file, target.file[keys == fold])
        selected = allowed & data.center
        m = target.center & (keys == fold)
        p['tab_all'][m] = classification([a[selected] for a in x], data.labels[selected], [a[m] for a in z], 'wide', estimators)
        for f in np.unique(target.file[m]):
            mask = m & (target.file == f)
            sessions = np.unique(data.file[selected])
            a, b = distances(data, target, allowed, f)
            d = .66 * a + .34 * b
            size = 4 if d.min() < 4.5 else 7
            nearest = sessions[np.argsort(d)[:size]]
            near = selected & np.isin(data.file, nearest)
            out = classification([v[near] for v in x], data.labels[near], [v[mask] for v in z], 'narrow', estimators)
            p['tab_local'][mask] = out
            local_weight = .72 if d.min() < 4.5 else .39
            p['tab_pooled'][mask] = mix((out, local_weight), (p['tab_all'][mask], 1 - local_weight))
        print(f'{action}, fold {fold}, {np.unique(target.file[m]).tolist()}, {perf_counter() - clock:.1f} seconds', flush=True)
    if action == 'submit':
        np.savez(OUTPUT / 'test_pretrained.npz', action_id=target.ids, **p)
        return
    mask = target.center
    p = {k: v[mask] for k, v in p.items()}
    score_cv(p, data.labels[mask], data.file[mask])
    np.savez(OUTPUT / f'pretrained_{action}.npz', labels=data.labels[mask], files=data.file[mask], **p)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['submit', 'group', 'session'])
    parser.add_argument('--estimators', type=int, default=3)
    args = parser.parse_args()
    with open(CHECKPOINT, 'rb') as model:
        if hashlib.file_digest(model, 'sha256').hexdigest() != SHA256:
            raise ValueError('TabICLv2 weights do not match the published release SHA-256')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        run(args.action, args.estimators)
