"""Per-window feature extraction for the Aura live model (self-contained, no file-level statistics).

Input to `window_features`: one 1.4 s window, EMG (n, 8) and optionally IMU (n, 6) + imu_new flags (n,).
Every quantity is computed from that window alone.
"""
import numpy as np
from scipy import signal, stats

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


def tangent_fixed(C, ref):
    """C (n, B, 8, 8), ref (B, 8, 8) fixed training reference -> (n, B*36) tangent vectors."""
    C = regularize(C)
    out = np.zeros(C.shape[:2] + (len(IU[0]),))
    for b in range(C.shape[1]):
        P = invsqrtm(ref[b])
        out[:, b] = logm(P @ C[:, b] @ P)[:, IU[0], IU[1]] * WU
    return out.reshape(len(C), -1)

FS = 250.0; NFFT = 512
FR = np.fft.rfftfreq(NFFT, 1 / FS)
def band(a, b):
    return (FR >= a) & (FR < b)
BANDS = {'lo': band(4, 18), 'b1': band(20, 46), 'b3': band(74, 96), 'b4': band(104, 116), 'mid': band(54, 56.5) | band(63.5, 66.5)}
BANDS['bb'] = BANDS['b1'] | BANDS['b3'] | BANDS['b4'] | BANDS['mid']
BNAMES = ['lo', 'b1', 'b3', 'b4', 'bb']
EMGMASK = BANDS['bb']
SOS = {'b1': signal.butter(4, [20, 46], 'bandpass', fs=FS, output='sos'), 'b3': signal.butter(4, [73, 97], 'bandpass', fs=FS, output='sos'),
       'b4': signal.butter(4, [103, 117], 'bandpass', fs=FS, output='sos'), 'hp': signal.butter(4, 20, 'hp', fs=FS, output='sos')}
NOTCH = [signal.iirnotch(f, 15, FS) for f in (50, 60, 100, 120)]

def despike(x, k=10.0):
    med = np.median(x, 0); mad = np.median(np.abs(x - med), 0) * 1.4826 + 1e-6
    return np.clip(x, med - k * mad, med + k * mad)

def detrend(x):
    n = len(x); t = np.arange(n) - (n - 1) / 2
    x = x - x.mean(0)
    return x - np.outer(t, (t[:, None] * x).sum(0) / (t ** 2).sum())

def robust_cov(Z, c=2.5, iters=5):
    """Huber-type M-estimator of scatter: down-weights the transient bursts (packet-loss/radio artefacts)."""
    p = Z.shape[1]
    S = np.cov(Z.T) + 1e-9 * np.eye(p)
    for _ in range(iters):
        dm = np.sqrt(np.einsum('ij,jk,ik->i', Z, np.linalg.inv(S), Z) / p)
        w = np.minimum(1.0, c / np.maximum(dm, 1e-9))
        S = (Z * (w ** 2)[:, None]).T @ Z / (w ** 2).sum()
    return S

def one(r):
    x0 = r['emg'].astype(np.float64)[:400]
    n = len(x0)
    x = detrend(despike(x0))
    # (a) FFT band cross-spectral covariances (hum bins excluded by band design)
    W = np.hanning(n)[:, None]
    X = np.fft.rfft(x * W, NFFT, axis=0) / np.sqrt((W ** 2).sum())
    covs = np.stack([(X[BANDS[b]].conj().T @ X[BANDS[b]]).real / BANDS[b].sum() for b in BNAMES])
    # (b) robust covariances of band-passed / notched / differenced EMG
    rc = []
    for nm in ['b1', 'b3', 'b4']:
        rc.append(robust_cov(signal.sosfiltfilt(SOS[nm], x, axis=0)[10:-10]))
    h = signal.sosfiltfilt(SOS['hp'], x, axis=0)
    for bb, aa in NOTCH:
        h = signal.filtfilt(bb, aa, h, axis=0)
    rc.append(robust_cov(h[10:-10]))
    rc.append(robust_cov(np.diff(x, axis=0)))
    # (c) hand-crafted EMG time-domain / spectral / envelope features
    P = np.abs(X) ** 2
    Xn = np.fft.rfft(x, NFFT, axis=0); Xn[~EMGMASK] = 0
    y = np.fft.irfft(Xn, NFFT, axis=0)[:n]
    f = {}
    d1 = np.diff(y, axis=0); d2 = np.diff(d1, axis=0)
    v0 = y.var(0) + 1e-9; v1 = d1.var(0) + 1e-9; v2 = d2.var(0) + 1e-9
    mob = np.sqrt(v1 / v0); comp = np.sqrt(v2 / v1) / mob
    thr = 0.01 * np.sqrt(v0)
    zc = ((y[:-1] * y[1:] < 0) & (np.abs(y[:-1] - y[1:]) > thr)).mean(0)
    ssc = (d1[:-1] * d1[1:] < 0).mean(0)
    wl = np.log(np.abs(d1).mean(0) + 1e-9); mav = np.log(np.abs(y).mean(0) + 1e-9)
    sk = stats.skew(y, axis=0); ku = np.log(stats.kurtosis(y, axis=0) + 3.5)
    Pm = P[EMGMASK]; fm = FR[EMGMASK]
    cen = (Pm * fm[:, None]).sum(0) / (Pm.sum(0) + 1e-12)
    mdf = fm[np.argmax(np.cumsum(Pm, 0) / (Pm.sum(0) + 1e-12) >= 0.5, axis=0)]
    env = np.array([np.log((y[i] ** 2).mean(0) + 1e-9) for i in np.array_split(np.arange(n), 4)]) - np.log(v0)
    tt = (np.arange(n) - (n - 1) / 2) / FS
    sl = (tt[:, None] * (x0 - x0.mean(0))).sum(0) / (tt ** 2).sum()
    for c in range(8):
        f[f'mob{c}'] = mob[c]; f[f'comp{c}'] = comp[c]; f[f'zc{c}'] = zc[c]; f[f'ssc{c}'] = ssc[c]
        f[f'wl{c}'] = wl[c]; f[f'mav{c}'] = mav[c]; f[f'sk{c}'] = sk[c]; f[f'ku{c}'] = ku[c]
        f[f'cen{c}'] = cen[c]; f[f'mdf{c}'] = mdf[c]
        for j in range(4):
            f[f'env{j}_{c}'] = env[j, c]
        f[f'slope{c}'] = np.sign(sl[c]) * np.log1p(abs(sl[c]))
    # (d) IMU features (new samples only; sample-and-hold rows skipped)
    m = r['imu'].astype(np.float64)[:400]; inew = r['inew'][:400] == 1
    mm = m[inew] if inew.sum() >= 8 else m
    mm = mm - mm.mean(0); nm_ = len(mm)
    for k, ax in enumerate(['ax', 'ay', 'az', 'gx', 'gy', 'gz']):
        v = mm[:, k]
        f[f'{ax}_lstd'] = np.log(v.std() + 1e-4); f[f'{ax}_lrng'] = np.log(v.max() - v.min() + 1e-4)
        f[f'{ax}_ltv'] = np.log(np.abs(np.diff(v)).mean() + 1e-4) if nm_ > 2 else -9
        th = np.array_split(v, 3); f[f'{ax}_d13'] = th[2].mean() - th[0].mean()
    for nmz, sl_ in (('acc', slice(0, 3)), ('gyr', slice(3, 6))):
        mag = np.sqrt((mm[:, sl_] ** 2).sum(1))
        f[f'{nmz}_lmag'] = np.log(np.sqrt((mag ** 2).mean()) + 1e-4); f[f'{nmz}_lmax'] = np.log(mag.max() + 1e-4)
        for j, th in enumerate(np.array_split(mag, 3)):
            f[f'{nmz}_e{j}'] = np.log((th ** 2).mean() + 1e-6)
        f[f'{nmz}_tpk'] = np.argmax(mag) / max(nm_ - 1, 1)
        ev = np.linalg.eigvalsh(np.cov(mm[:, sl_].T) + 1e-6 * np.eye(3))
        f[f'{nmz}_ev0'] = np.log(ev[0]); f[f'{nmz}_ev2'] = np.log(ev[2])
    return covs.astype(np.float32), np.stack(rc).astype(np.float32), f

