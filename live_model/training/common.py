"""Aura calibration-free EMG challenge - shared utilities (data, windows, SPD geometry, per-file normalisation).

Project layout expected (PROJECT env var or argv): <project>/train/train_*.xlsx, <project>/test/test_*.xlsx,
<project>/sample_submission.csv. If <project>/cache/train/*.parquet exists it is used instead of the xlsx.
Intermediate files go to <project>/claude_cache/.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

PROJECT = Path(os.environ.get('PROJECT', Path(__file__).resolve().parent.parent))
CACHE = PROJECT / 'claude_cache'
CACHE.mkdir(exist_ok=True)
CH = [f'ch{i}' for i in range(1, 9)]
ACC = ['ax', 'ay', 'az']; GYR = ['gx', 'gy', 'gz']
CLASSES = ['rest', 'fist', 'open', 'point', 'pinch', 'thumb-up']
C2I = {c: i for i, c in enumerate(CLASSES)}
WIN = 1.4
N_TRAIN, N_TEST = 28, 5

def _read(split, i):
    pq = PROJECT / 'cache' / split / f'{split}_{i}.parquet'
    if pq.exists():
        return pd.read_parquet(pq)
    try:
        return pd.read_excel(PROJECT / split / f'{split}_{i}.xlsx', engine='calamine')
    except Exception:
        return pd.read_excel(PROJECT / split / f'{split}_{i}.xlsx')

def load_train(i):
    return _read('train', i)

def load_test(i):
    return _read('test', i)

def guided_segments(df):
    """Contiguous guided runs; gidx = ordinal of the gesture a segment belongs to (a rest -> the following gesture)."""
    key = df.label.fillna('NA').astype(str) + '|' + df.label_source.fillna('NA').astype(str)
    gid = (key != key.shift()).cumsum().values
    t = df.t.values; src = df.label_source.values; lab = df.label.values
    out = []
    b = np.flatnonzero(np.r_[True, gid[1:] != gid[:-1], True])
    for a, e in zip(b[:-1], b[1:]):
        if src[a] == 'guided':
            out.append(dict(label=lab[a], t0=t[a], t1=t[e - 1]))
    seg = pd.DataFrame(out)
    seg['dur'] = seg.t1 - seg.t0
    g = (seg.label != 'rest').values
    gi = np.cumsum(g) - 1
    nxt = np.full(len(seg), -1); j = -1
    for k in range(len(seg) - 1, -1, -1):
        if g[k]:
            j = gi[k]
        nxt[k] = gi[k] if g[k] else j
    seg['gidx'] = nxt
    return seg

# ---------------------------------------------------------------- SPD geometry
IU = np.triu_indices(8)
WU = np.where(IU[0] == IU[1], 1.0, np.sqrt(2.0))

def _eig_fn(C, fn):
    s, v = np.linalg.eigh(C)
    return (v * fn(s)[..., None, :]) @ np.swapaxes(v, -1, -2)

def regularize(C, eps=1e-3):
    tr = np.trace(C, axis1=-2, axis2=-1)[..., None, None] / C.shape[-1]
    return C + eps * tr * np.eye(C.shape[-1])

def logm(C):
    return _eig_fn(C, lambda s: np.log(np.maximum(s, 1e-12)))

def expm(C):
    return _eig_fn(C, np.exp)

def invsqrtm(C):
    return _eig_fn(C, lambda s: 1.0 / np.sqrt(np.maximum(s, 1e-12)))

def le_mean(C):
    return expm(logm(C).mean(0))

def tangent(C, rec, ref_mode='rec', ref_mask=None, global_ref=None):
    """(N,B,8,8) covariances -> (N,B*36) tangent vectors. 'rec': whiten by the recording's own log-Euclidean mean
    (unsupervised, computed from that recording's windows), 'global': by a fixed reference."""
    C = regularize(C)
    out = np.zeros(C.shape[:2] + (36,))
    if ref_mode == 'rec':
        for r in np.unique(rec):
            m = rec == r
            mr = m if ref_mask is None else (m & ref_mask)
            for b in range(C.shape[1]):
                P = invsqrtm(le_mean(C[mr, b]))
                out[m, b] = logm(P @ C[m, b] @ P)[:, IU[0], IU[1]] * WU
    else:
        for b in range(C.shape[1]):
            P = invsqrtm(global_ref[b])
            out[:, b] = logm(P @ C[:, b] @ P)[:, IU[0], IU[1]] * WU
    return out.reshape(len(C), -1)

def rec_z(X, rec, ref_mask=None):
    X = X.copy()
    for r in np.unique(rec):
        m = rec == r
        mr = m if ref_mask is None else (m & ref_mask)
        X[m] = (X[m] - X[mr].mean(0)) / (X[mr].std(0) + 1e-6)
    return X

def stretch(T, rec, ref_mask=None, per_band=36):
    """Per-recording dispersion normalisation (unsupervised): each band's tangent vectors are divided by the
    recording's RMS tangent norm, computed from that recording's own windows."""
    T = T.copy()
    for r in np.unique(rec):
        m = rec == r
        mr = m if ref_mask is None else (m & ref_mask)
        for b in range(0, T.shape[1], per_band):
            sl = slice(b, b + per_band)
            T[m, sl] /= np.sqrt((T[mr, sl] ** 2).sum(1).mean()) + 1e-9
    return T
