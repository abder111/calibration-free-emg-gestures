"""Step 2: person-matched, drift-aware hierarchical LDA ensemble. One code path for CV and for the submission.

For a target recording (a held-out train session in CV, or a test file):
  1. match training sessions without labels: energy distance between the target's windows and each session's
     centre windows in standardized global tangent space; keep sessions within `margin` of the nearest, cut at the
     largest gap (>= `gap`) of the sorted distances;
  2. views:
     hk    - hierarchical LDA: class means from the matched sessions, within-class covariance pooled over all
             sessions (50%) and the matched sessions (50%), shrinkage 0.3; 'rest' modelled as 5 sub-classes (the 5
             gesture blocks, which carry the slow within-session EMG drift) and merged back; EQUAL class priors;
     lr_m  - logistic regression on the matched sessions;
     svm_m - RBF SVM on the matched sessions (crops within +-0.3 s of centre);
     et    - ExtraTrees (10 classes incl. the rest sub-classes) on the matched sessions;
     a target whose nearest training session is far (energy distance > far_d) uses tangent vectors that are also
     dispersion-normalised per recording (unsupervised, from its own windows);
  3. geometric-mean blend, then each window is labelled by the argmax of its own probabilities.
HOST RULES (Discussion, Nov 2026): no protocol class counts/proportions at inference (no assignment, rebalancing or
protocol priors). This pipeline uses only per-file statistics of the test inputs (normalisation reference, person
matching) - "Category 2", to be disclosed - and predicts every window independently.
Usage: python model.py cv | python model.py submit <name>
"""
import sys, time, warnings
from fractions import Fraction
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesClassifier
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from common import *

CFG = dict(margin=5.0, gap=2.0, min_keep=2, far_d=4.5, shrink=0.3, lam=0.5, lr_C=0.01, svm_C=1.0, svm_off=0.3, et_trees=400, et_mf=0.1, et_leaf=3, et_seeds=3)
# person groups (from label-based transfer clustering of the train sessions) - used ONLY to summarise CV, never by the model
GROUP = {1: 9, 2: 6, 3: 7, 4: 7, 5: 12, 6: 8, 7: 11, 8: 10, 9: 5, 10: 3, 11: 1, 12: 9, 13: 5, 14: 9, 15: 3, 16: 4, 17: 11, 18: 11, 19: 11, 20: 7, 21: 7, 22: 2, 23: 3, 24: 3, 25: 8, 26: 11, 27: 6, 28: 6}
MULTI = [k for k in GROUP if sum(GROUP[t] == GROUP[k] for t in GROUP) > 1]
TEST_PEOPLE = [6, 25, 10, 15, 23, 24, 2, 27, 28]

# ------------------------------------------------------------------ data
meta = pd.read_parquet(CACHE / 'meta_train.parquet'); tmeta = pd.read_parquet(CACHE / 'meta_test.parquet')
Z = np.load(CACHE / 'features.npz')
H = pd.read_parquet(CACHE / 'hand_train.parquet'); Ht = pd.read_parquet(CACHE / 'hand_test.parquet')
y = meta.label.values; s = meta.session.values; cen = meta.center.values; off = meta.off.values; AO = np.abs(off)
blk = meta.gidx.values // 6
ft = tmeta.file.values
C5, C5t = Z['covs'].astype(float), Z['covs_t'].astype(float)
RC, RCt = Z['rob'].astype(float), Z['rob_t'].astype(float)
T5, R5 = tangent(C5, s, 'rec', ref_mask=cen), tangent(RC, s, 'rec', ref_mask=cen)
T5t, R5t = tangent(C5t, ft, 'rec'), tangent(RCt, ft, 'rec')
HZ, HZt = rec_z(H.values, s, ref_mask=cen), rec_z(Ht[H.columns].values, ft)
X, Xt = np.c_[T5, R5, HZ], np.c_[T5t, R5t, HZt]
# far targets (no close training session): tangent vectors also dispersion-normalised per recording
XS, XSt = np.c_[stretch(T5, s, cen), stretch(R5, s, cen), HZ], np.c_[stretch(T5t, ft), stretch(R5t, ft), HZt]
gref = np.stack([le_mean(regularize(C5[cen, b])) for b in range(C5.shape[1])])
G, Gt = tangent(C5, s, 'global', global_ref=gref), tangent(C5t, ft, 'global', global_ref=gref)
LAB10 = np.where(y == 0, blk, y + 4)          # rest -> 5 block sub-classes (0..4), gestures -> 5..9
GR = [[0, 1, 2, 3, 4], [5], [6], [7], [8], [9]]
EQUAL10 = np.r_[np.full(5, 1 / 30), np.full(5, 1 / 6)]   # rest's 1/6 split over its 5 sub-classes
yc, sc = y[cen], s[cen]

def energy(A, B):
    return 2 * cdist(A, B).mean() - cdist(A, A).mean() - cdist(B, B).mean()

_zs = StandardScaler().fit(G[cen])
_FS = {j: _zs.transform(G[cen & (s == j)]) for j in range(1, N_TRAIN + 1)}
D = np.array([[energy(_FS[i], _FS[j]) if i != j else 0.0 for j in range(1, N_TRAIN + 1)] for i in range(1, N_TRAIN + 1)])
Dt = np.array([[energy(_zs.transform(Gt[ft == k]), _FS[j]) for j in range(1, N_TRAIN + 1)] for k in range(1, N_TEST + 1)])

def select(d, cfg=CFG):
    dmin = min(d.values())
    keep = sorted([j for j, v in d.items() if v < dmin + cfg['margin']], key=d.get)
    ds = np.array([d[j] for j in keep])
    if len(ds) > 1:
        g = np.diff(ds); k = int(np.argmax(g))
        if g[k] >= cfg['gap'] and k + 1 >= cfg['min_keep']:
            keep = keep[:k + 1]
    return keep

# ------------------------------------------------------------------ hierarchical LDA
class HLDA:
    def __init__(self, shrink, lam):
        self.shrink, self.lam = shrink, lam
    def fit(self, X, lab, sess, matched, K):
        mu_s, R, Rm = {}, [], []
        for j in np.unique(sess):
            m = sess == j
            mu = np.stack([X[m & (lab == c)].mean(0) if (m & (lab == c)).any() else X[m].mean(0) for c in range(K)])
            mu_s[j] = mu
            r = X[m] - mu[lab[m]]; R.append(r)
            if j in matched:
                Rm.append(r)
        S = (1 - self.lam) * np.cov(np.vstack(R).T) + self.lam * np.cov(np.vstack(Rm).T)
        S = (1 - self.shrink) * S + self.shrink * np.trace(S) / len(S) * np.eye(len(S))
        self.Sinv = np.linalg.inv(S)
        self.mu = np.mean([mu_s[j] for j in matched], 0)
        self.logp = np.log(np.full(K, 1.0 / K))
        return self
    def scores(self, X, mu=None):
        mu = self.mu if mu is None else mu
        return X @ self.Sinv @ mu.T - 0.5 * np.einsum('kd,de,ke->k', mu, self.Sinv, mu) + self.logp
    def proba(self, X, mu=None):
        L = self.scores(X, mu)
        return np.exp(L - logsumexp(L, 1, keepdims=True))

def collapse(P10):
    return np.stack([P10[:, g].sum(1) for g in GR], 1)

def wblend(views, extra=None, w_extra=1.0):
    """Weighted geometric-mean blend of the views (weights VIEW_W, default 1), optionally with an external view."""
    L = sum(VIEW_W.get(k, 1.0) * np.log(v + 1e-6) for k, v in views.items())
    wsum = sum(VIEW_W.get(k, 1.0) for k in views)
    if extra is not None:
        L = L + w_extra * np.log(extra + 1e-6); wsum += w_extra
    L = L / wsum
    Q = np.exp(L - L.max(1, keepdims=True))
    return Q / Q.sum(1, keepdims=True)

def gblend(Ps):
    L = sum(np.log(P + 1e-6) for P in Ps) / len(Ps)
    Q = np.exp(L - L.max(1, keepdims=True))
    return Q / Q.sum(1, keepdims=True)

def predict_target(Xtarget, dists, allowed, cfg=CFG, et_seeds=None, X=X):
    """X: training feature matrix in the same normalisation as Xtarget."""
    d = {j: dists[j] for j in allowed}
    mates = select(d, cfg)
    tr = np.isin(s, allowed)
    m = HLDA(cfg['shrink'], cfg['lam']).fit(X[tr], LAB10[tr], s[tr], mates, 10)
    m.logp = np.log(EQUAL10)                      # equal prior for each of the 6 final classes (no protocol prior)
    views = {'hk': collapse(m.proba(Xtarget))}
    mt = np.isin(s, mates)
    views['lr_m'] = make_pipeline(StandardScaler(), LogisticRegression(C=cfg['lr_C'], max_iter=3000)).fit(X[mt], y[mt]).predict_proba(Xtarget)
    ms = mt & (AO <= cfg['svm_off'] + 1e-9)
    views['svm_m'] = make_pipeline(StandardScaler(), SVC(C=cfg['svm_C'], gamma='scale', probability=True, random_state=0)).fit(X[ms], y[ms]).predict_proba(Xtarget)
    seeds = range(cfg['et_seeds'] if et_seeds is None else et_seeds)
    views['et'] = np.mean([collapse(ExtraTreesClassifier(cfg['et_trees'], max_features=cfg['et_mf'], min_samples_leaf=cfg['et_leaf'], n_jobs=2,
                                                        random_state=sd).fit(X[mt], LAB10[mt]).predict_proba(Xtarget)) for sd in seeds], 0)
    return wblend(views), views, mates

def run_cv():
    t0 = time.time()
    P = np.zeros((cen.sum(), 6)); per = {}
    for ss in range(1, N_TRAIN + 1):
        mm = sc == ss
        allowed = [j for j in range(1, N_TRAIN + 1) if j != ss]
        d = {j: D[ss - 1, j - 1] for j in allowed}
        XX = XS if min(d.values()) > CFG['far_d'] else X
        P[mm], _, mates = predict_target(XX[cen][mm], d, allowed, et_seeds=1, X=XX)
        per[ss] = f1_score(yc[mm], P[mm].argmax(1), average='macro')
        print(f'session {ss:2d} matched {mates} -> macro-F1 {per[ss]:.3f}', flush=True)
    mean = lambda L: np.mean([per[k] for k in L])
    g = f1_score(yc, P.argmax(1), average='macro')
    print(f'CV argmax macro-F1: global {g:.3f} | per-recording all28 {mean(list(per)):.3f} | multi-session people {mean(MULTI):.3f} | test-people {mean(TEST_PEOPLE):.3f} [{time.time() - t0:.0f}s]')
    np.savez(CACHE / 'oof.npz', P=P, y=yc, s=sc)

def run_submit(name):
    t0 = time.time()
    P = np.zeros((len(Xt), 6)); lab = np.zeros(len(Xt), int)
    allowed = list(range(1, N_TRAIN + 1))
    for k in range(1, N_TEST + 1):
        mm = ft == k
        d = {j: Dt[k - 1, j - 1] for j in allowed}
        far = min(d.values()) > CFG['far_d']
        P[mm], views, mates = predict_target((XSt if far else Xt)[mm], d, allowed, X=XS if far else X)
        if EXTRA is not None:   # own views + external pipeline (weight EXTRA_W), weighted geometric mean
            P[mm] = wblend(views, EXTRA[mm], EXTRA_W)
        lab[mm] = P[mm].argmax(1)                  # each window on its own - no count/proportion constraint
        print(f'test_{k}: n={mm.sum()} matched {mates}{" (far: dispersion-normalised)" if far else ""} predicted {np.bincount(lab[mm], minlength=6).tolist()}', flush=True)
    sub = pd.read_csv(PROJECT / 'sample_submission.csv')
    sub['gesture'] = sub.action_id.map(dict(zip(tmeta.action_id.values, [CLASSES[i] for i in lab])))
    assert sub.gesture.notna().all() and sub.action_id.is_unique and len(sub) == len(tmeta)
    out = PROJECT / 'outputs' / 'claude' / f'{name}.csv'; out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    np.savez(CACHE / f'test_{name}.npz', action_id=tmeta.action_id.values, P=P, pred=lab)
    print('wrote', out, sub.gesture.value_counts().to_dict(), f'[{time.time() - t0:.0f}s]')

EXTRA, EXTRA_W = None, 1.0
VIEW_W = {}   # e.g. {'hk': 0.5, 'lr_m': 0.5, 'svm_m': 1, 'et': 1.5}; default 1 each

if __name__ == '__main__':
    # optional: python model.py submit <name> --extra cache/final_submission_v7_v5_plus_hybrid.npz  (blend with the v7 pipeline's
    # per-window probabilities - raw model outputs, no count/proportion step)
    if '--extra-w' in sys.argv:          # weight of the external pipeline relative to each of the 4 own views (default 1)
        EXTRA_W = float(Fraction(sys.argv[sys.argv.index('--extra-w') + 1]))
    if '--weights' in sys.argv:          # e.g. --weights hk=0.5,lr_m=0.5,svm_m=1,et=1.5
        VIEW_W.update({k: float(Fraction(v)) for k, v in (kv.split('=') for kv in sys.argv[sys.argv.index('--weights') + 1].split(','))})
    if '--extra' in sys.argv:
        f = np.load(PROJECT / sys.argv[sys.argv.index('--extra') + 1], allow_pickle=True)
        pos = {a: i for i, a in enumerate(f['action_id'])}
        EXTRA = f['prob'][[pos[a] for a in tmeta.action_id.values]]
    run_cv() if sys.argv[1] == 'cv' else run_submit(sys.argv[2] if len(sys.argv) > 2 else 'submission_claude')
