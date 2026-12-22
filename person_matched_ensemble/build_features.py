"""Step 1: cut windows in the test format and compute per-window covariances + hand-crafted features."""
import sys, pickle, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import signal, stats
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from common import *

GEST_OFFS = np.round(np.arange(-0.8, 0.8001, 0.1), 3)    # crops of the 3 s gesture segment (test = centre crop)
REST_OFFS = np.round(np.arange(-0.08, 0.0801, 0.04), 3)  # crops of the 1.57 s rest segment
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

def windows_train():
    recs = []
    for sess in range(1, N_TRAIN + 1):
        df = load_train(sess); seg = guided_segments(df); t = df.t.values
        for k, r in seg.iterrows():
            if r.dur < 1.3:
                continue
            d0 = (r.dur - WIN) / 2
            for e in (REST_OFFS if r.label == 'rest' else GEST_OFFS):
                t0 = r.t0 + d0 + e
                if t0 < r.t0 - 0.03 or t0 + WIN > r.t1 + 0.03:
                    continue
                i0, i1 = np.searchsorted(t, t0, 'left'), np.searchsorted(t, t0 + WIN, 'left')
                w = df.iloc[i0:i1]
                if len(w) < 100:
                    continue
                emg = w[CH].values.astype(np.float64); imu = w[ACC + GYR].values.astype(np.float64)
                recs.append(dict(session=sess, label=C2I[r.label], seg=k, gidx=int(r.gidx), off=float(e), center=abs(e) < 1e-9,
                                 emg=(emg - emg.mean(0)).astype(np.float32), imu=(imu - imu.mean(0)).astype(np.float32),
                                 inew=w.imu_new.values.astype(np.int8), t=(w.t.values - w.t.values[0]).astype(np.float32)))
        print('train', sess, len(recs), flush=True)
    return recs

def windows_test():
    out = []
    for f in range(1, N_TEST + 1):
        df = load_test(f)
        for aid, w in df.groupby('action_id', sort=False):
            out.append(dict(file=f, action_id=aid, emg=w[CH].values.astype(np.float32), imu=w[ACC + GYR].values.astype(np.float32),
                            inew=w.imu_new.values.astype(np.int8), t=w.t.values.astype(np.float32)))
    return out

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

if __name__ == '__main__':
    t0 = time.time()
    tr = windows_train(); te = windows_test()
    with Pool(int(os.environ.get('NPROC', 2))) as p:
        R = p.map(one, tr, chunksize=200); Rt = p.map(one, te, chunksize=50)
    meta = pd.DataFrame([{k: v for k, v in r.items() if k not in ('emg', 'imu', 'inew', 't')} for r in tr])
    tmeta = pd.DataFrame([{k: v for k, v in r.items() if k not in ('emg', 'imu', 'inew', 't')} for r in te])
    np.savez_compressed(CACHE / 'features.npz', covs=np.stack([a[0] for a in R]), covs_t=np.stack([a[0] for a in Rt]),
                        rob=np.stack([a[1] for a in R]), rob_t=np.stack([a[1] for a in Rt]))
    pd.DataFrame([a[2] for a in R]).to_parquet(CACHE / 'hand_train.parquet')
    pd.DataFrame([a[2] for a in Rt]).to_parquet(CACHE / 'hand_test.parquet')
    meta.to_parquet(CACHE / 'meta_train.parquet'); tmeta.to_parquet(CACHE / 'meta_test.parquet')
    print(f'features done: {len(R)} train windows, {len(Rt)} test windows [{time.time() - t0:.0f}s]')
