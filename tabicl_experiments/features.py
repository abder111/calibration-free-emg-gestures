"""Sensor features from one mean-centred, nominal 1.4-second Aura action."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
_original_path = sys.path.copy()
sys.path.insert(0, str(ROOT / 'person_matched_ensemble'))
try:
    from common import ACC, CH, GYR, CLASSES, guided_segments, load_train, load_test
    from build_features import one as legacy_features
finally:
    sys.path[:] = _original_path

CACHE = ROOT / 'cache' / 'aura_signal_features.npz'
SESSIONS = tuple(session for session in range(1, 29) if session != 23)
FS = 250
FREQUENCIES = np.fft.rfftfreq(512, 1 / FS)
BANDS = ((12, 24), (24, 45), (54, 57), (64, 77), (78, 96), (104, 116))
MASKS = [(FREQUENCIES >= lo) & (FREQUENCIES < hi) for lo, hi in BANDS]
SOS = signal.butter(3, [20, 115], 'bandpass', fs=FS, output='sos')
NOTCHES = [signal.iirnotch(f, 9, FS) for f in (50, 60, 100)]


def centered(x):
    return x - x.mean(axis=0, keepdims=True)


def robust_signal(x):
    median = np.median(x, axis=0)
    width = np.maximum(1e-5, np.median(np.abs(x - median), axis=0) * 1.4826)
    return signal.detrend(np.clip(x, median - 9 * width, median + 9 * width), axis=0)


def covariance(x):
    x = centered(x)
    return (x.T @ x) / len(x)


def logpower(x):
    return np.log(np.maximum(x, 1e-10))


def motion_features(imu, fresh):
    fresh_imu = imu if fresh is None or np.count_nonzero(fresh) < 12 else imu[fresh]
    m = centered(fresh_imu)
    result = []
    for triad in (m[:, :3], m[:, 3:]):
        smooth = signal.savgol_filter(triad, 9, 2, axis=0)
        gram = covariance(smooth)
        magnitude = np.linalg.norm(smooth, axis=1)
        speed = np.linalg.norm(np.diff(smooth, axis=0), axis=1)
        result.extend((
            logpower(np.diag(gram)), logpower(np.linalg.eigvalsh(gram)),
            logpower(np.quantile(magnitude, [0.25, 0.5, 0.8, 0.95])),
            logpower(np.quantile(speed, [0.5, 0.8, 0.95])),
            logpower(np.quantile(np.abs(smooth), [0.5, 0.9], axis=0)).ravel(),
            logpower(np.stack([np.mean(part ** 2, axis=0) for part in np.array_split(smooth, 3)])).ravel(),
            (gram / (np.trace(gram) + 1e-9))[np.triu_indices(3)],
        ))
    return np.concatenate(result)


def muscle_features(emg):
    x = robust_signal(emg)
    taper = np.hanning(len(x))[:, None]
    spectrum = np.fft.rfft(x * taper, 512, axis=0) / np.sqrt(np.sum(taper ** 2))
    cross_spectra = [(z.conj().T @ z).real / len(z) for z in (spectrum[mask] for mask in MASKS)]
    y = signal.sosfiltfilt(SOS, x, axis=0)
    for b, a in NOTCHES:
        y = signal.filtfilt(b, a, y, axis=0)
    y = y[9:-9]
    diff = np.diff(y, axis=0)
    frequency_power = logpower(np.stack([np.diag(cov) for cov in cross_spectra]))
    energy = np.stack([np.mean(part ** 2, axis=0) for part in np.array_split(y, 8)])
    log_energy = logpower(energy)
    envelope = np.exp(0.5 * (log_energy - np.median(log_energy, axis=0)))
    spatial = log_energy - np.median(log_energy, axis=1, keepdims=True)
    common = np.median(y, axis=1, keepdims=True)
    differential = y - common
    contrasts = np.stack([np.mean(part ** 2, axis=0) for part in np.array_split(differential, 8)])
    quartiles = (0.25, 0.5, 0.85)
    activity = np.concatenate((
        np.quantile(log_energy, quartiles, axis=0).ravel(),
        np.quantile(spatial, quartiles, axis=0).ravel(),
        np.quantile(logpower(contrasts), quartiles, axis=0).ravel(),
        np.quantile(np.abs(y), (0.5, 0.9), axis=0).ravel(),
        np.quantile(np.abs(diff) / (np.sqrt(energy.mean(0)) + 1e-6), (0.5, 0.9), axis=0).ravel(),
        np.quantile(log_energy - np.median(log_energy, axis=0), (0.15, 0.85), axis=0).ravel(),
        (frequency_power - np.median(frequency_power, axis=0)).ravel(),
        logpower(np.mean(y ** 2, axis=0)),
        logpower(np.mean(differential ** 2, axis=0)),
    ))
    spectra = np.stack(cross_spectra + [covariance(y), covariance(diff), covariance(envelope)])
    return spectra, activity


def extract(emg, imu, fresh=None):
    emg = centered(np.asarray(emg, dtype=np.float64)[:400])
    imu = centered(np.asarray(imu, dtype=np.float64)[:400])
    if len(emg) < 100 or emg.shape != (len(emg), 8) or imu.shape != (len(emg), 6):
        raise ValueError('Expected aligned EMG (n, 8) and IMU (n, 6), with at least 100 rows')
    fresh = None if fresh is None else np.asarray(fresh[:400], dtype=bool)
    cov, muscle = muscle_features(emg)
    classic, scatter, hand = legacy_features({
        'emg': emg, 'imu': imu,
        'inew': np.zeros(len(emg), dtype=bool) if fresh is None else fresh,
    })
    return tuple(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                 for a in (classic, scatter, np.array(list(hand.values())), cov, muscle,
                           motion_features(imu, fresh)))


def train_windows(session):
    df = load_train(session)
    time = df.t.to_numpy()
    emg, imu = df[CH].to_numpy(), df[ACC + GYR].to_numpy()
    fresh = df.imu_new.to_numpy(dtype=bool)
    for segment, row in guided_segments(df).iterrows():
        if row.dur < 1.3:
            continue
        start = (row.t0 + row.t1 - 1.4) / 2
        offsets = (0.0, -0.07, 0.07) if row.label == 'rest' else (0.0, -0.15, 0.15, -0.3, 0.3, -0.55, 0.55)
        for offset in offsets:
            left = start + offset
            if left < row.t0 - 0.03 or left + 1.4 > row.t1 + 0.03:
                continue
            first, last = np.searchsorted(time, (left, left + 1.4))
            if last - first < 100:
                continue
            sl = slice(first, last)
            yield (session, segment, CLASSES.index(row.label), min(4, int(row.gidx) // 6), offset), (emg[sl], imu[sl], fresh[sl])


def train_file(session):
    records, x = zip(*[(meta, extract(*signals)) for meta, signals in train_windows(session)])
    return records, x


def test_windows(file):
    df = load_test(file)
    expected = {'action_id', 't', 'emg_new', 'imu_new', *CH, *ACC, *GYR}
    if set(df.columns) != expected or not df.action_id.str.fullmatch(r'a\d+').all():
        raise ValueError(f'Test file {file} does not match the v2 schema')
    for action, window in df.groupby('action_id', sort=False):
        yield (file, action), (window[CH].to_numpy(), window[ACC + GYR].to_numpy(), window.imu_new.to_numpy())


def test_file(file):
    ids, x = zip(*[(meta, extract(*signals)) for meta, signals in test_windows(file)])
    return ids, x


def build():
    with ProcessPoolExecutor(max_workers=4) as pool:
        train = list(pool.map(train_file, SESSIONS))
        test = list(pool.map(test_file, range(1, 6)))
    def stack(parts):
        return [np.stack(column) for column in zip(*(row for _, rows in parts for row in rows))]
    train_meta = np.array([row for rows, _ in train for row in rows])
    test_meta = np.array([row for rows, _ in test for row in rows])
    names = ('classic', 'scatter', 'hand', 'spectra', 'muscle', 'motion')
    values = {f'{name}_{split}': a for split, parts in (('train', train), ('test', test))
              for name, a in zip(names, stack(parts))}
    np.savez(CACHE, train_meta=train_meta, test_meta=test_meta, **values)
    print(f'{len(train_meta)} train crops, {len(test_meta)} test actions -> {CACHE}', flush=True)


if __name__ == '__main__':
    build()
