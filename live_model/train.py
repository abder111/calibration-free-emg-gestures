"""Rebuild model/aura_live_model.joblib from the competition training data.

    python train.py --data /path/to/competition_data      # folder with train/*.xlsx, test/*.xlsx, sample_submission.csv
    python train.py --data ... --cv                        # also print leave-one-PERSON-out CV (new-user setting)

Uses only labelled training recordings. train_23 is left out (part of it overlaps test_3).
"""
import argparse, os, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aura_features as AF

EXCLUDE = [23]
# person id of each training session (sessions of the same participant share an id), used only for CV folds
PERSON = {1: 9, 2: 6, 3: 7, 4: 7, 5: 12, 6: 8, 7: 11, 8: 10, 9: 5, 10: 3, 11: 1, 12: 9, 13: 5, 14: 9, 15: 3, 16: 4,
          17: 11, 18: 11, 19: 11, 20: 7, 21: 7, 22: 2, 23: 3, 24: 3, 25: 8, 26: 11, 27: 6, 28: 6}
ET = dict(n_estimators=300, max_features=0.1, min_samples_leaf=3, random_state=0)


def build_cache(data, work):
    work.mkdir(parents=True, exist_ok=True)
    for nm in ['train', 'test', 'sample_submission.csv']:
        if not (work / nm).exists():
            (work / nm).symlink_to(Path(data).resolve() / nm)
    if not (work / 'claude_cache' / 'features.npz').exists():
        env = dict(os.environ, PROJECT=str(work))
        subprocess.run([sys.executable, str(HERE / 'training' / 'build_features.py')], env=env, check=True)
    cache = work / 'claude_cache'
    meta = pd.read_parquet(cache / 'meta_train.parquet')
    Z = np.load(cache / 'features.npz')
    H = pd.read_parquet(cache / 'hand_train.parquet')
    keep = ~meta.session.isin(EXCLUDE).values
    return meta[keep].reset_index(drop=True), Z['covs'][keep].astype(float), Z['rob'][keep].astype(float), H[keep].reset_index(drop=True)


def make_spec(covs, rob, H, cen, cols):
    ref_c = np.stack([AF.le_mean(AF.regularize(covs[cen, b])) for b in range(covs.shape[1])])
    ref_r = np.stack([AF.le_mean(AF.regularize(rob[cen, b])) for b in range(rob.shape[1])])
    X = np.c_[AF.tangent_fixed(covs, ref_c), AF.tangent_fixed(rob, ref_r), H[cols].values]
    return dict(ref_covs=ref_c, ref_rob=ref_r, hand_cols=list(cols)), np.nan_to_num(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--work', default=str(HERE / '_work'))
    ap.add_argument('--cv', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    meta, covs, rob, H = build_cache(a.data, Path(a.work))
    y, cen, person = meta.label.values, meta.center.values, meta.session.map(PERSON).values
    imu_cols = [c for c in H.columns if c[:3] in ('ax_', 'ay_', 'az_', 'gx_', 'gy_', 'gz_', 'acc', 'gyr')]
    emg_cols = [c for c in H.columns if c not in imu_cols]
    model = {}
    for name, cols in (('emg_imu', list(emg_cols) + imu_cols), ('emg_only', emg_cols)):
        spec, X = make_spec(covs, rob, H, cen, cols)
        if a.cv:
            P = np.zeros((cen.sum(), 6)); pc = person[cen]
            for g in np.unique(person):
                tr = person != g
                P[pc == g] = ExtraTreesClassifier(n_jobs=-1, **ET).fit(X[tr], y[tr]).predict_proba(X[cen & (person == g)])
            print(f'{name}: leave-one-person-out macro-F1 {f1_score(y[cen], P.argmax(1), average="macro"):.3f}', flush=True)
        spec['members'] = [(ExtraTreesClassifier(n_jobs=-1, **ET).fit(X, y), 1.0)]
        model[name] = spec
    out = HERE / 'model' / 'aura_live_model.joblib'; out.parent.mkdir(exist_ok=True)
    joblib.dump(model, out, compress=3)
    print(f'saved {out} ({out.stat().st_size / 1e6:.0f} MB) [{time.time() - t0:.0f}s]')


if __name__ == '__main__':
    main()
