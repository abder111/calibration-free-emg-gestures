"""One-window Aura inference with only fixed parameters learned during training."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from ensemble import combine, load
from features import test_windows
from model import CLASSES, OUTPUT, LiveModel, extract, individual_features, save_submission


class SingleWindow:
    def __init__(self, path=Path(__file__).with_name('ensemble.json')):
        with open(path) as config:
            self.conf = json.load(config)['single_window']
        names = self.conf['near']
        if 'core_live' in names:
            self.core = LiveModel(*joblib.load(OUTPUT / 'live_model.joblib'))
        if 'motion_live' in names:
            from motion import LiveMotion
            self.motion = LiveMotion()
        if 'neural_live' in names:
            from neural import LiveNeural
            self.neural = LiveNeural()

    def predict_proba(self, emg, imu, imu_new=None):
        p = {}
        if hasattr(self, 'core'):
            c, r, h, z, m, i = extract(emg, imu, imu_new)
            features = individual_features([v[None].astype(float) for v in (c, r, z)],
                                           [v[None].astype(float) for v in (h, m, i)])
            p['core_live'] = self.core.predict_features(features)
        if hasattr(self, 'motion'):
            p['motion_live'] = self.motion.predict_proba_window(emg, imu, imu_new)[None]
        if hasattr(self, 'neural'):
            p['neural_live'] = self.neural.predict_proba_window(emg, imu, imu_new)[None]
        return combine(p, None, self.conf)[0]

    def predict_window(self, emg, imu, imu_new=None):
        return str(CLASSES[self.predict_proba(emg, imu, imu_new).argmax()])


def verify(path):
    predictor = SingleWindow(path)
    ids, values, runtime = [], [], []
    for file in range(1, 6):
        for (_, aid), window in test_windows(file):
            started = perf_counter()
            values.append(predictor.predict_proba(*window))
            runtime.append(perf_counter() - started)
            ids.append(aid)
    values = np.asarray(values)
    components, test_ids, _, _, _ = load('test', list(predictor.conf['near']))
    predicted = combine(components, None, predictor.conf)
    ab = {aid: i for i, aid in enumerate(test_ids)}
    expected = predicted[[ab[aid] for aid in ids]]
    if not np.array_equal(expected.argmax(1), values.argmax(1)):
        raise ValueError('Live path and batch cache disagreed on class predictions')
    save_submission(ids, values, 'sub_aura_single_window')
    print(f'{len(ids)} independent windows, median inference {1000 * np.median(runtime):.1f} ms, '
          f'p95 {1000 * np.quantile(runtime, .95):.1f} ms')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=Path(__file__).with_name('ensemble.json'), type=Path)
    with threadpool_limits(1):
        verify(parser.parse_args().config)
