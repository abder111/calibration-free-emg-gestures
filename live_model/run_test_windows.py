"""Demo / check: feed every v2 test window to predict() ONE AT A TIME and write a submission-format CSV.

    python run_test_windows.py --data /path/to/competition_data [--out predictions_live.csv]
"""
import argparse, time
from pathlib import Path
import numpy as np, pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import predict, _load

def read(f):
    f = Path(f)
    return pd.read_parquet(f) if f.suffix == '.parquet' else pd.read_excel(f)

ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--out', default='predictions_live.csv')
a = ap.parse_args()
data = Path(a.data)
files = sorted((data / 'test').glob('test_*.xlsx')) or sorted(data.glob('test_*.parquet')) or sorted((data / 'test').glob('test_*.parquet'))
_load()
pred, times = {}, []
for f in files:
    df = read(f)
    for aid, w in df.groupby('action_id', sort=False):
        t0 = time.perf_counter(); pred[aid] = predict(w); times.append(time.perf_counter() - t0)
    print(f.name, 'done', flush=True)
sub = pd.DataFrame({'action_id': list(pred), 'gesture': list(pred.values())})
sub.to_csv(a.out, index=False)
print(f'{len(sub)} windows -> {a.out} | {np.mean(times) * 1000:.0f} ms per window (median {np.median(times) * 1000:.0f} ms)')
print(sub.gesture.value_counts().to_dict())
