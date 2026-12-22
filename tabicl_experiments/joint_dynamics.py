"""Multi-scale EMG envelopes and IMU rotation–translation features from one window."""

import argparse
from time import perf_counter

import numpy as np
from scipy import signal
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import uniform_filter1d
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from cross_session_kernel import combine_kernels, motion_distance, pair_kernel, predict_kernel, train_projection
from features import CACHE, ROOT, SESSIONS, centered, logpower, robust_signal, test_windows, train_windows
from modal import ModalData, normal_scores
from model import OUTPUT, Data, distances, read_groups, sample_balance, score_cv, source_weights


DYNAMICS = ROOT / 'cache' / 'aura_joint_dynamics.npz'
PHASES = 72
DURATION = 1.4
PASS = signal.butter(3, (20., 108.), btype='bandpass', fs=250., output='sos')
NOTCHES = [signal.iirnotch(f, 12, 250.) for f in (50., 60., 100.)]


def rescale_samples(x):
    start = np.linspace(0, 1, len(x))
    end = np.linspace(0, 1, PHASES)
    return np.column_stack([np.interp(end, start, x[:, k]) for k in range(x.shape[1])])


def covariance_stats(x):
    estimate = x.T @ x / len(x)
    eig = np.maximum(np.linalg.eigvalsh(estimate), 1e-10)
    return np.r_[logpower(np.diag(estimate)), logpower(eig), logpower(eig / eig.sum())]


def prediction_geometry(gyro, acc, difference=0):
    """Estimate how much the measured acceleration agrees with rigid-body dynamics."""
    theta = cumulative_trapezoid(gyro * (np.pi / 180), dx=DURATION / (PHASES - 1), axis=0, initial=0)
    theta = centered(theta)
    if difference:
        theta = theta[difference:] - theta[:-difference]
        acc = acc[difference:] - acc[:-difference]
        theta, acc = centered(theta), centered(acc)
    else:
        theta = signal.detrend(theta, axis=0)
        acc = signal.detrend(acc, axis=0)
    # Integrated rotations drive changes in the acceleration caused by gravity.
    skew = np.zeros((len(theta), 3, 3))
    skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0] = theta.T
    x = (skew.transpose(0, 2, 1) - skew).reshape(-1, 3)
    y = acc.ravel()
    gram = x.T @ x
    ridge = .065 * np.trace(gram) / 3 + .00008
    estimate = np.linalg.solve(gram + ridge * np.eye(3), x.T @ y)
    mag = max(np.linalg.norm(estimate), 1e-5)
    reference = estimate / mag
    expected = (x @ estimate).reshape(-1, 3)
    residual = acc - expected
    total_power = max(np.sum(y**2), 1e-8)
    axial = acc @ reference
    tangential = acc - axial[:, None] * reference
    return np.r_[reference, .5 * logpower(mag), 1. - np.sum(residual**2) / total_power,
                 np.sum(expected**2) / total_power, covariance_stats(residual),
                 logpower(np.mean(axial**2)), logpower(np.mean(np.sum(tangential**2, axis=1)))]


def vector_motion(imu, fresh):
    m = np.asarray(imu, dtype=float)
    if fresh is not None and np.count_nonzero(fresh) >= 12:
        m = m[np.asarray(fresh, dtype=bool)]
    m = centered(rescale_samples(m))
    m = signal.savgol_filter(m, 7, 2, axis=0)
    a, g = m[:, :3], m[:, 3:]
    result = [prediction_geometry(g, a, level) for level in (0, 3, 8)]
    for triad in (a, g):
        n = np.linalg.norm(triad, axis=1)
        spec = np.fft.rfft(triad * np.hanning(PHASES)[:, None], axis=0)[1:]
        total = np.sum(np.abs(spec)**2, axis=1)
        result.extend((logpower(np.quantile(n, [.15, .55, .9, .98])), logpower(np.array([b.sum() for b in np.array_split(total, 5)]))))
        for step in (1, 3, 8, 18):
            v = (triad[step:] - triad[:-step]) / np.sqrt(step)
            result.append(covariance_stats(v))
            result.append(logpower(np.quantile(np.linalg.norm(v, axis=1), [.25, .6, .9])))
    return np.concatenate(result), m


def pulse_features(emg, motion):
    calibrated = signal.sosfiltfilt(PASS, robust_signal(emg), axis=0)
    for b, a in NOTCHES:
        calibrated = signal.filtfilt(b, a, calibrated, axis=0)
    quadrature = np.abs(signal.hilbert(calibrated, axis=0))**2
    powers = []
    for width in (7, 17, 43):
        amp = logpower(rescale_samples(uniform_filter1d(quadrature, width, axis=0)))
        contrast = amp - np.median(amp, axis=1, keepdims=True)
        edge = np.diff(amp, axis=0)
        # Sensor order is available, and channel-sorted statistics add montage robustness.
        for value in (amp, contrast):
            powers.append(np.quantile(value, [.12, .5, .88], axis=0).ravel())
            powers.append(covariance_stats(centered(value)))
        powers.append(logpower(np.quantile(np.abs(edge), [.5, .9], axis=0)).ravel())
    movement = np.column_stack((motion, np.linalg.norm(motion[:, :3], axis=1), np.linalg.norm(motion[:, 3:], axis=1)))
    envelope = logpower(rescale_samples(uniform_filter1d(quadrature, 17, axis=0)))
    for step in (0, 3, 8):
        pair = np.column_stack((envelope, movement))
        if step:
            pair = pair[step:] - pair[:-step]
        pair = centered(pair)
        pair /= np.sqrt(np.sum(pair**2, axis=0)) + 1e-7
        cross = pair[:, :8].T @ pair[:, 8:]
        powers.append(np.linalg.svd(cross, compute_uv=False))
        powers.append(np.quantile(np.abs(cross), [.25, .5, .85, .95], axis=0).ravel())
    return np.concatenate(powers)


def extract(emg, imu, fresh):
    movement, aligned_imu = vector_motion(imu, fresh)
    muscle = pulse_features(emg, aligned_imu)
    return tuple(np.nan_to_num(x, posinf=0., neginf=0.).astype(np.float32) for x in (movement, muscle))


def prepare():
    arrays = {}
    with np.load(CACHE) as stored:
        base_meta = {split: stored[f'{split}_meta'] for split in ('train', 'test')}
    for split, files, windows in (('train', SESSIONS, train_windows), ('test', range(1, 6), test_windows)):
        collected = []
        for f in files:
            collected.extend((meta, *extract(*source)) for meta, source in windows(f))
        meta, imu, emg = (np.stack(col) for col in zip(*collected))
        if not np.array_equal(base_meta[split], meta):
            raise ValueError(f'Raw {split} windows do not match the main registered features')
        arrays[f'{split}_motion'] = imu
        arrays[f'{split}_muscle'] = emg
        print(f'prepared {split}: {len(imu)} windows', flush=True)
    np.savez(DYNAMICS, **arrays)


def representations(data, split):
    modal = ModalData(data, split)
    with np.load(DYNAMICS) as prepared:
        imu, emg = (prepared[f'{split}_{name}'] for name in ('motion', 'muscle'))
    return (modal.imu_rank, normal_scores(imu, data), modal.emg_rank, normal_scores(emg, data)), modal.imu


def run(action, train, x, raw_imu):
    target = Data('test') if action == 'submit' else train
    q, target_imu = representations(target, 'test') if action == 'submit' else (x, raw_imu)
    grouping = read_groups() if action == 'group' else {}
    keys = ('dynamics_joint', 'dynamics_imu')
    probs = {nm: np.full((len(target.file), 6), np.nan) for nm in keys}
    for f in np.unique(target.file):
        start = perf_counter()
        allowed = np.ones(len(train.file), dtype=bool)
        if action == 'group':
            allowed = np.array([grouping[n] != grouping[f] for n in train.file])
        elif action == 'session':
            allowed = train.file != f
        source = allowed & train.center
        test = (target.file == f) & target.center
        sessions = np.unique(train.file[source])
        cov, spectral = distances(train, target, allowed, f)
        near = np.clip((7. - cov.min()) / 5., 0, 1)
        d = motion_distance(raw_imu, target_imu, source, test, sessions, train.file)
        w_imu = softmax(-d / .23)
        w_emg = softmax(-(.65 * cov + .35 * spectral) / (3.3 - near * 2.05))
        y = train.labels[source]
        weights = sample_balance(y, .75)
        raw_axes, projected = zip(*(train_projection(source_block[source], y, train.file[source], target_block[test])
                                     for source_block, target_block in zip(x, q)))
        kernels = [pair_kernel(*axis) for axis in (*raw_axes, *projected)]
        for kind, modality, importance in (('dynamics_joint', [.19, .36, .20, .25], .50 * (w_imu + w_emg)),
                                           ('dynamics_imu', [.35, .65, 0., 0.], w_imu)):
            w = (.35 + .65 * source_weights(train, source, sessions, importance)) * weights
            modality = np.asarray(modality)
            kernel = combine_kernels(kernels, np.r_[.52 * modality, .48 * modality])
            probs[kind][test] = predict_kernel(kernel, y, w, .46)
        print(f'{action}, file={f}, {perf_counter() - start:.1f} seconds', flush=True)
    if action == 'submit':
        np.savez(OUTPUT / 'test_joint_dynamics.npz', action_id=target.ids, **probs)
    else:
        m = train.center
        prob = {name: p[m] for name, p in probs.items()}
        score_cv(prob, train.labels[m], train.file[m])
        np.savez(OUTPUT / f'joint_dynamics_{action}.npz', labels=train.labels[m], files=train.file[m], **prob)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='+', choices=['prepare', 'group', 'session', 'submit'])
    args = parser.parse_args()
    start = perf_counter()
    with threadpool_limits(1):
        if 'prepare' in args.action:
            prepare()
        jobs = [kind for kind in args.action if kind != 'prepare']
        if jobs:
            train = Data('train')
            if 23 in train.file:
                raise ValueError('Training cache unexpectedly includes recording 23')
            x, imu = representations(train, 'train')
            for action in jobs:
                run(action, train, x, imu)
    print(f'{perf_counter() - start:.1f} seconds', flush=True)
