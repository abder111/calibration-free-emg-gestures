"""Contrastive temporal sensor classifier trained across labeled Aura recordings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
import torch
from lightgbm import LGBMClassifier
from scipy import signal
from scipy.special import softmax
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from cross_session_kernel import motion_distance
from features import CACHE, ROOT, SESSIONS, centered, robust_signal, test_windows, train_windows
from joint_dynamics import representations
from model import OUTPUT, Data, distances, read_groups, sample_balance, score_cv, source_weights


CURVE_CACHE = ROOT / 'cache' / 'aura_learned_sensor.npz'
PHASES = np.linspace(0, 1, 48)
PASS = [signal.butter(3, band, 'bandpass', fs=250, output='sos') for band in ((22, 46), (69, 108))]
KINDS = ('learned_joint', 'learned_motion', 'learned_joint_prototypes', 'learned_motion_prototypes')
BOOST_KINDS = ('sensor_boost_joint', 'sensor_boost_motion')


def phase_sample(x):
    start = np.linspace(0, 1, len(x))
    return np.column_stack([np.interp(PHASES, start, c) for c in x.T])


def shape_normalize(x):
    x = centered(x)
    return np.clip(x / np.maximum(x.std(axis=0), 1e-4), -4, 4)


def curves(emg, imu, fresh):
    emg = robust_signal(np.asarray(emg, dtype=float))
    muscle = []
    for filt in PASS:
        a = np.abs(signal.hilbert(signal.sosfiltfilt(filt, emg, axis=0), axis=0))
        x = np.log(np.maximum(phase_sample(signal.savgol_filter(a, 15, 2, axis=0)), 1e-4))
        muscle.extend((x, np.quantile(x, [.2, .5, .8], axis=1).T))
    if fresh is not None and np.count_nonzero(fresh) >= 12:
        imu = imu[np.asarray(fresh, dtype=bool)]
    x = signal.savgol_filter(centered(phase_sample(imu)), 7, 2, axis=0)
    speed = np.gradient(x, axis=0)
    acc, gyro = slice(None, 3), slice(3, 6)
    norms = [np.linalg.norm(t[:, s], axis=1) for t in (x, speed) for s in (acc, gyro)]
    kin = np.column_stack((x, speed, *norms))
    return shape_normalize(np.column_stack(muscle)).T.astype(np.float32), shape_normalize(kin).T.astype(np.float32)


def read_file(request):
    split, file = request
    windows = train_windows(file) if split == 'train' else test_windows(file)
    return tuple(map(np.stack, zip(*[(meta, *curves(*x)) for meta, x in windows])))


def prepare():
    data = {}
    with ProcessPoolExecutor(max_workers=2) as pool, np.load(CACHE) as stored:
        for split, files in [('train', SESSIONS), ('test', range(1, 6))]:
            parts = list(pool.map(read_file, [(split, f) for f in files]))
            meta, emg, imu = map(np.concatenate, zip(*parts))
            if not np.array_equal(meta, stored[f'{split}_meta']):
                raise ValueError(f'Temporal data are misaligned with the registered {split} windows')
            data.update({f'{split}_temporal_emg': emg, f'{split}_temporal_imu': imu})
            print('Prepared', split, len(meta), flush=True)
    np.savez(CURVE_CACHE, **data)


class Modality(nn.Module):
    def __init__(self, curve_dim, static_dim):
        super().__init__()
        self.temporal = nn.Sequential(nn.AvgPool1d(2), nn.Conv1d(curve_dim, 24, 5, padding=2), nn.GELU(),
                                      nn.Conv1d(24, 24, 3, dilation=2, padding=2), nn.GELU())
        self.static = nn.Sequential(nn.Dropout(.10), nn.Linear(static_dim, 72), nn.LayerNorm(72), nn.GELU())
        self.project = nn.Sequential(nn.Dropout(.12), nn.Linear(120, 64), nn.GELU(), nn.Linear(64, 32))

    def forward(self, sequence, static):
        phase = self.temporal(sequence)
        pooled = torch.cat((phase.mean(dim=-1), phase.amax(dim=-1), self.static(static)), dim=1)
        return F.normalize(self.project(pooled), dim=1)


class Encoder(nn.Module):
    def __init__(self, channels, widths):
        super().__init__()
        self.emg, self.imu = [Modality(n, w) for n, w in zip(channels, widths)]
        self.mix = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 32))
        self.logit_joint = nn.Parameter(torch.randn(6, 32) * .10)
        self.logit_imu = nn.Parameter(torch.randn(6, 32) * .10)

    def forward(self, e_time, i_time, e_static, i_static):
        emg = self.emg(e_time, e_static)
        imu = self.imu(i_time, i_static)
        if self.training:
            # Keep the fusion model useful when EMG placement shifts.
            emg = emg * (torch.rand((len(emg), 1), device=emg.device) > .17)
        fusion = F.normalize(self.mix(torch.cat((emg, imu), dim=1)), dim=1)
        lp = 10. * fusion @ F.normalize(self.logit_joint, dim=1).T
        lq = 10. * imu @ F.normalize(self.logit_imu, dim=1).T
        return fusion, imu, lp, lq


def objective(z, labels, files):
    cross = files[:, None] != files[None, :]
    positive = cross & (labels[:, None] == labels[None, :])
    similarities = z @ z.T / .18
    similarities = similarities.masked_fill(~cross, -1e4)
    normalized = similarities - similarities.logsumexp(1, keepdim=True)
    return -((normalized * positive).sum(1) / positive.sum(1).clamp(min=1)).mean()


def select_static(a, b, y):
    with np.errstate(divide='ignore', invalid='ignore'):
        score = np.nan_to_num(f_classif(a, y)[0], nan=0.)
    column = np.argsort(score, kind='stable')[-min(96, len(score)):]
    scale = StandardScaler().fit(a[:, column])
    return tuple(np.clip(scale.transform(v[:, column]), -5., 5.) for v in (a, b))


def raw_inputs(data, split):
    sy, imu = representations(data, split)
    with np.load(CURVE_CACHE) as stored:
        emg = stored[f'{split}_temporal_emg']
        motion = stored[f'{split}_temporal_imu']
    emg_static = np.column_stack(sy[2:])
    imu_static = np.column_stack(sy[:2])
    return (emg, motion, emg_static, imu_static), imu


def fit_pair(source, target, labels, files, epochs, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    source, target = list(source), list(target)
    for i in (2, 3):
        source[i], target[i] = select_static(source[i], target[i], labels)
    to_tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    source, target = tuple(map(to_tensor, source)), tuple(map(to_tensor, target))
    network = Encoder([a.shape[1] for a in source[:2]], [a.shape[1] for a in source[2:]])
    opt = torch.optim.AdamW(network.parameters(), lr=.0019, weight_decay=.009)
    y = torch.from_numpy(labels.astype(np.int64))
    f = torch.from_numpy(files.astype(np.int64))
    pools = [np.flatnonzero(labels == label) for label in range(6)]
    batch = 120
    for epoch in range(epochs):
        network.train()
        opt.param_groups[0]['lr'] = .0019 * (.25 + .75 * (.5 + .5 * np.cos(np.pi * epoch / epochs)))
        for _ in range((len(labels) + batch - 1) // batch):
            # Balanced sampling is used only on labeled training windows.
            idx = np.concatenate([rng.choice(pool, batch // 6, replace=True) for pool in pools])
            a = [v[idx] for v in source]
            for i in (0, 1):
                a[i] = torch.roll(a[i], int(rng.integers(-4, 5)), dims=-1)
                a[i] = a[i] * (1. + .11 * torch.randn((len(idx), a[i].shape[1], 1)))
            for i in (2, 3):
                a[i] = a[i] + .10 * torch.randn_like(a[i])
            z, i, pc, pi = network(*a)
            loss = .54 * F.cross_entropy(pc, y[idx], label_smoothing=.06) + .46 * F.cross_entropy(pi, y[idx], label_smoothing=.06)
            loss = loss + .28 * (.54 * objective(z, y[idx], f[idx]) + .46 * objective(i, y[idx], f[idx]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    network.eval()
    with torch.inference_mode():
        tr = network(*source)
        pred = network(*target)
    return [x.numpy() for x in tr[:2]], [x.numpy() for x in pred]


def prototype(x, z, y, files, source_files, weight):
    # Per-class means depend exclusively on the labeled source windows.
    means = np.stack([[x[(files == f) & (y == label)].mean(0) if np.any((files == f) & (y == label))
                       else x[y == label].mean(0) for label in range(6)] for f in source_files])
    dot = np.einsum('nd,fcd->nfc', z, means)
    return np.sum(softmax(10. * dot, axis=2) * weight[None, :, None], axis=1)


def temporal_summaries(x):
    segments = np.array_split(x, 6, axis=-1)
    features = [(s * s).mean(axis=-1) for s in segments]
    features.extend((np.abs(np.diff(x, n=step, axis=-1)).mean(-1) for step in (1, 2, 4)))
    features.extend((np.mean(x[..., step:] * x[..., :-step], axis=-1) for step in (2, 4, 8, 12)))
    return np.column_stack(features)


def boosted_inputs(data, split):
    sr, imu = raw_inputs(data, split)
    e, i = sr[2:]
    ep, ip = [temporal_summaries(x) for x in sr[:2]]
    return (np.column_stack((e, ep)), np.column_stack((i, imu, ip))), imu


def transfer_features(x, labels, files, sessions, importance, width):
    contrasts = np.empty((len(sessions), 6, x.shape[1]), dtype=float)
    typical = [np.mean(x[labels == k], axis=0) for k in range(6)]
    scale = np.maximum(np.std(x, axis=0), 1e-5)
    for i, file in enumerate(sessions):
        own = files == file
        for label in range(6):
            v = own & (labels == label)
            contrasts[i, label] = x[v].mean(0) if v.any() else typical[label]
    contrasts = (contrasts - contrasts.mean(axis=1, keepdims=True)) / scale
    effect = np.average(contrasts, axis=0, weights=importance)
    variability = np.average((contrasts - effect) ** 2, axis=0, weights=importance)
    strength = effect ** 2 / (.38 + variability)
    score = .62 * strength.mean(axis=0) + .38 * strength.max(axis=0)
    return np.argsort(score, kind='stable')[-width:]


def run_boost(action, train, sig, raw_imu):
    submit = action == 'submit'
    test = Data('test') if submit else train
    q, raw_q = boosted_inputs(test, 'test') if submit else (sig, raw_imu)
    groups = read_groups() if action == 'group' else {}
    p = {nm: np.full((len(test.file), 6), np.nan) for nm in BOOST_KINDS}
    for i, file in enumerate(np.unique(test.file)):
        here = (test.file == file) & test.center
        if submit:
            source = train.center
        elif groups:
            source = train.center & np.array([groups[f] != groups[file] for f in train.file])
        else:
            source = train.center & (train.file != file)
        lab, f = train.labels[source], train.file[source]
        sessions = np.unique(f)
        d1, d2 = distances(train, test, source, file)
        di = motion_distance(raw_imu, raw_q, source, here, sessions, train.file)
        w_imu = softmax(-di / .27)
        w_emg = softmax(-(.66 * d1 + .34 * d2) / (1.45 if d1.min() < 4.5 else 3.25))
        w_fusion = .62 * w_emg + .38 * w_imu
        tr, target = [], []
        for (x, y), w, width in zip(zip(sig, q), (w_fusion, w_imu), (70, 72)):
            cols = transfer_features(x[source], lab, f, sessions, .30 / len(sessions) + .70 * w, width)
            tr.append(x[source][:, cols]); target.append(y[here][:, cols])
        for j, (name, w) in enumerate(zip(BOOST_KINDS, (w_fusion, w_imu))):
            a, b = [np.column_stack(s[j:]) for s in (tr, target)]
            weight = sample_balance(lab, .66) * (.44 + .56 * source_weights(train, source, sessions, w))
            model = LGBMClassifier(n_estimators=92, num_leaves=12, max_depth=5, min_child_samples=15,
                                   learning_rate=.055, reg_lambda=2.2, colsample_bytree=.66,
                                   n_jobs=1, verbosity=-1, random_state=129)
            model.fit(a, lab, sample_weight=weight)
            p[name][here] = model.booster_.predict(b)
        print(action, i + 1, int(file), flush=True)
    p = {k: v[test.center] for k, v in p.items()}
    if submit:
        np.savez(OUTPUT / 'test_learned_sensor_boost.npz', action_id=test.ids[test.center], **p)
    else:
        y = train.labels[train.center]
        files = train.file[train.center]
        score_cv(p, y, files)
        np.savez(OUTPUT / f'learned_sensor_boost_{action}.npz', labels=y, files=files, **p)


def run(action, train, sig, raw_imu, epochs, seed):
    submit = action == 'submit'
    test = Data('test') if submit else train
    q, raw_q = raw_inputs(test, 'test') if submit else (sig, raw_imu)
    groups = read_groups() if action == 'group' else {}
    target_key = np.array([groups[s] if groups else s for s in test.file])
    p = {nm: np.full((len(test.file), 6), np.nan) for nm in KINDS}
    for i, key in enumerate([None] if submit else np.unique(target_key)):
        target = test.center if submit else test.center & (target_key == key)
        allowed = np.ones(len(train.file), dtype=bool) if submit else ~np.isin(train.file, np.unique(test.file[target]))
        selected = allowed & (np.abs(train.offset) <= .16)
        labels, files = train.labels[selected], train.file[selected]
        ref, result = fit_pair([x[selected] for x in sig], [x[target] for x in q], labels, files, epochs, seed)
        j, k, joint, motion = result
        global_files = np.unique(files)
        p[KINDS[0]][target] = softmax(joint / 1.22, axis=1)
        p[KINDS[1]][target] = softmax(motion / 1.22, axis=1)
        query_files = test.file[target]
        for file in np.unique(query_files):
            mask = query_files == file
            m = (test.file == file) & target
            d1, d2 = distances(train, test, allowed, file)
            raw_d = motion_distance(raw_imu, raw_q, allowed & train.center, m, global_files, train.file)
            w_imu = softmax(-raw_d / .24)
            w_emg = softmax(-(.66 * d1 + .34 * d2) / (1.35 if d1.min() < 4.5 else 3.2))
            weights = (.55 * w_emg + .45 * w_imu, w_imu)
            for name, a, b, weight, lp in zip(KINDS[2:], ref, (j, k), weights, (joint, motion)):
                wp = .82 * weight + .18 / len(weight)
                proto = prototype(a, b[mask], labels, files, global_files, wp)
                p[name][m] = .66 * proto + .34 * softmax(lp[mask] / 1.22, axis=1)
        print(action, i + 1, np.unique(test.file[target]).tolist(), flush=True)
    p = {k: v[test.center] for k, v in p.items()}
    if submit:
        np.savez(OUTPUT / 'test_learned_sensor.npz', action_id=test.ids[test.center], **p)
    else:
        y = train.labels[train.center]
        f = train.file[train.center]
        score_cv(p, y, f)
        np.savez(OUTPUT / f'learned_sensor_{action}.npz', labels=y, files=f, **p)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='+', choices=['prepare', 'group', 'session', 'submit'])
    parser.add_argument('--epochs', type=int, default=13)
    parser.add_argument('--seed', type=int, default=601)
    parser.add_argument('--boost', action='store_true')
    opt = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        if 'prepare' in opt.action:
            prepare()
        jobs = [a for a in opt.action if a != 'prepare']
        if jobs:
            feature_data = Data('train')
            if 23 in feature_data.file:
                raise ValueError('Rebuild training features with train_23 excluded')
            assembler = boosted_inputs if opt.boost else raw_inputs
            sensor_features, imu = assembler(feature_data, 'train')
            for job in jobs:
                if opt.boost:
                    run_boost(job, feature_data, sensor_features, imu)
                else:
                    run(job, feature_data, sensor_features, imu, opt.epochs, opt.seed)
    print(f'{perf_counter() - start:.1f} seconds', flush=True)
