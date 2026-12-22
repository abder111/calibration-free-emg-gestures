"""Score and reproduce the selected Aura ensembles from independently fitted model scores."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit, softmax
from sklearn.metrics import f1_score

from model import OUTPUT, save_submission

ROUTES = {
    's4': ('reference', 's4'),
    's5': ('reference', 's5'),
    's5_signal': ('reference', 's5_signal'),
    'weighted': ('core', 'weighted'),
    'core': ('core', 'blend'),
    'core_live': ('core', 'live'),
    'spatial': ('spatial', 'spatial'),
    'imu_rank': ('modal', 'imu_rank'),
    'imu_raw': ('modal', 'imu_raw'),
    'emg_rank': ('modal', 'emg_rank'),
    'align': ('alignment', 'align'),
    'neural_batch': ('neural', 'batch'),
    'neural_live': ('neural', 'live'),
    'stable_joint': ('stable', 'stable_joint'),
    'stable_motion': ('stable', 'stable_motion'),
    'motion_live': ('motion', 'motion_live'),
    'tab_all': ('pretrained', 'tab_all'),
    'tab_local': ('pretrained', 'tab_local'),
    'tab_pooled': ('pretrained', 'tab_pooled'),
    'tab_stable': ('tab_views', 'tab_stable'),
    'tab_matched': ('tab_views', 'tab_matched'),
    'tab_hierarchy': ('tab_views', 'tab_hierarchy'),
    'tab_retrieved': ('tab_retrieved', 'tab_retrieved'),
    'tab_inertial': ('tab_inertial', 'tab_inertial'),
    'tab_prototypes': ('tab_prototypes', 'tab_prototypes'),
    'cross_kernel': ('cross_session_kernel', 'cross_kernel'),
    'cross_kernel_metric': ('cross_session_kernel', 'cross_kernel_metric'),
    'cross_kernel_imu': ('cross_session_kernel', 'cross_kernel_imu'),
    'cross_kernel_pair': ('cross_session_kernel_pair', 'cross_kernel_pair'),
    'cross_kernel_pair_imu': ('cross_session_kernel_pair', 'cross_kernel_pair_imu'),
    'dynamics_joint': ('joint_dynamics', 'dynamics_joint'),
    'dynamics_imu': ('joint_dynamics', 'dynamics_imu'),
    'transport_joint': ('kernel_transport', 'transport_joint'),
    'transport_motion': ('kernel_transport', 'transport_motion'),
    'phase_joint': ('temporal_filters', 'phase_joint'),
    'phase_motion': ('temporal_filters', 'phase_motion'),
    'spectral_geometry': ('spectral_geometry', 'spectral_geometry'),
    'mitra_joint': ('mitra_joint', 'mitra_joint'),
    'mitra_motion': ('mitra_motion', 'mitra_motion'),
    'learned_joint': ('learned_sensor', 'learned_joint'),
    'learned_motion': ('learned_sensor', 'learned_motion'),
    'learned_joint_prototypes': ('learned_sensor', 'learned_joint_prototypes'),
    'learned_motion_prototypes': ('learned_sensor', 'learned_motion_prototypes'),
    'gravity_joint': ('gravity_frame', 'gravity_joint'),
    'gravity_imu': ('gravity_frame', 'gravity_imu'),
    'motion_batch': ('motion', 'motion_batch'),
    'motion_weighted': ('motion', 'motion_weighted'),
}


def location(family, split):
    if family == 'core':
        return OUTPUT / ('test_probabilities.npz' if split == 'test' else f'cv_{split}.npz')
    return OUTPUT / (f'test_{family}.npz' if split == 'test' else f'{family}_{split}.npz')


def load(split, names):
    use = [ROUTES[name][0] for name in names]
    use.extend(['reference', 'core'])
    p, ids, y, d, files = {}, None, None, None, None
    for family in dict.fromkeys(use):
        loc = location(family, split)
        if not loc.exists():
            continue
        with np.load(loc) as store:
            if split == 'test':
                index = store['action_id']
                if ids is None:
                    ids = index
                by_action = {label: row for row, label in enumerate(index)}
                order = [by_action[label] for label in ids]
            else:
                _y, _files = store['labels'], store['files']
                if y is None:
                    y, files = _y, _files
                if not (np.array_equal(_y, y) and np.array_equal(_files, files)):
                    raise ValueError(f'CV rows do not match for {loc.name}')
                order = slice(None)
            if 'distance' in store and d is None:
                d = store['distance'][order]
            for name in names:
                origin, key = ROUTES[name]
                if origin == family and key in store:
                    p[name] = store[key][order]
    return p, ids, y, d, files


def pair_predictions(split, *, ids=None, y=None, files=None):
    with np.load(location('pair_specialists', split)) as stored:
        if split == 'test':
            lookup = {action: row for row, action in enumerate(stored['action_id'])}
            order = [lookup[action] for action in ids]
        else:
            if not (np.array_equal(stored['labels'], y) and np.array_equal(stored['files'], files)):
                raise ValueError(f'CV rows do not match for pair specialists, {split}')
            order = slice(None)
        return stored['pairs'], stored['scores'][order]


def refine_pairs(probability, pair_scores, config):
    """Use each window's binary evidence within a pair while preserving its combined score."""
    pairs, scores = pair_scores
    updated = probability.copy()
    for column, (a, b) in enumerate(pairs):
        strength = config['weights'].get(f'{a},{b}', 0.)
        if strength <= 0:
            continue
        pair_mass = updated[:, [a, b]].sum(axis=1)
        conditional = np.clip(updated[:, b] / pair_mass, 1e-6, 1. - 1e-6)
        boosted = config.get('boosted_fraction', 1.)
        evidence = np.clip((1. - boosted) * scores[:, column, 0] + boosted * scores[:, column, 1], 1e-6, 1. - 1e-6)
        w = strength * pair_mass ** config.get('mass_power', 0.)
        probability_b = expit((1. - w) * logit(conditional) + w * logit(evidence))
        updated[:, a] = pair_mass * (1. - probability_b)
        updated[:, b] = pair_mass * probability_b
    return updated


def combine(components, distance, config, pair_scores=None):
    near_w, far_w = config['near'], config.get('far', config['near'])
    weight_names = list(dict.fromkeys([*near_w, *far_w]))
    missing = set(weight_names) - components.keys()
    if missing:
        raise ValueError(f'Missing fitted scores for {sorted(missing)}')
    if distance is None:
        if near_w != far_w:
            raise ValueError('Missing recording distances')
        gate = np.zeros(len(components[weight_names[0]]))
    else:
        lower, upper = config.get('gate', [1.5, 6.0])
        gate = np.clip((distance - lower) / (upper - lower), 0, 1)
    terms = np.stack([components[name] for name in weight_names], axis=1)
    near = np.array([near_w.get(key, 0.) for key in weight_names])
    far = np.array([far_w.get(key, 0.) for key in weight_names])
    weights = (1 - gate[:, None]) * (near / near.sum()) + gate[:, None] * (far / far.sum())
    linear = np.sum(weights[:, :, None] * terms, axis=1)
    geometric = softmax(np.sum(weights[:, :, None] * np.log(np.clip(terms, 1e-6, 1)), axis=1), axis=1)
    alpha = config.get('arithmetic', 0.)
    p = (1 - alpha) * geometric + alpha * linear
    p = p * np.asarray(config.get('calibration', np.ones(6)))[None, :]
    p = p / p.sum(axis=1, keepdims=True)
    additional = config.get('linear_additions', {})
    if additional:
        missing = additional.keys() - components.keys()
        if missing or sum(additional.values()) >= 1:
            raise ValueError(f'Invalid additional ensemble scores, missing {sorted(missing)}')
        p = (1. - sum(additional.values())) * p + sum(w * components[k] for k, w in additional.items())
    if 'pair_specialists' in config:
        if pair_scores is None:
            raise ValueError('Missing scores for binary gesture specialists')
        p = refine_pairs(p, pair_scores, config['pair_specialists'])
    return p


def metrics(y, p, files, d):
    pred = p.argmax(axis=1)
    f1 = lambda mask: float(f1_score(y[mask], pred[mask], labels=np.arange(6), average='macro', zero_division=0))
    per_recording = [f1(files == f) for f in np.unique(files)]
    result = {'macro_f1': f1(np.ones(len(y), dtype=bool)), 'mean_recording_f1': float(np.mean(per_recording)),
              'class_f1': f1_score(y, pred, labels=np.arange(6), average=None, zero_division=0).round(5).tolist()}
    if d is not None:
        near = d <= 4.5
        result['far_macro_f1'] = f1(~near) if np.any(~near) else None
        result['near_macro_f1'] = f1(near) if np.any(near) else None
    return result


def report(config_path):
    with open(config_path) as f:
        configs = json.load(f)
    names = list(ROUTES)
    comparison = {}
    for split in ('group', 'session'):
        p, _, y, distance, files = load(split, names)
        if not p:
            continue
        scores = {name: metrics(y, pred, files, distance) for name, pred in p.items()}
        for name, conf in configs.items():
            try:
                pair_scores = pair_predictions(split, y=y, files=files) if 'pair_specialists' in conf else None
                pred = combine(p, distance, conf, pair_scores)
            except (FileNotFoundError, ValueError):
                continue
            scores[name] = metrics(y, pred, files, distance)
        print(f'{split} CV ({len(y)} windows, {len(np.unique(files))} recordings)', flush=True)
        for name, result in sorted(scores.items(), key=lambda item: -item[1]['macro_f1']):
            def f(key):
                value = result.get(key)
                return f'{value:.4f}' if value is not None else '  n/a '
            print(f'  {name:18s} global {f("macro_f1")}  mean-file {f("mean_recording_f1")}  '
                  f'near {f("near_macro_f1")}  far {f("far_macro_f1")}')
        comparison[split] = scores
    filename = 'validation.json' if config_path.name == 'ensemble.json' else f'validation_{config_path.stem}.json'
    with open(OUTPUT / filename, 'w') as f:
        json.dump(comparison, f, indent=2)


def submit(config_path):
    with open(config_path) as src:
        configs = json.load(src)
    sources = list(dict.fromkeys(key for c in configs.values() for mode in ('near', 'far', 'linear_additions')
                                 for key in c.get(mode, {})))
    p, ids, _, d, _ = load('test', sources)
    for name, config in configs.items():
        pair_scores = pair_predictions('test', ids=ids) if 'pair_specialists' in config else None
        new = combine(p, d, config, pair_scores)
        save_submission(ids, new, f'sub_aura_{name}')
        print(f'{name} -> {OUTPUT / f"sub_aura_{name}.csv"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['report', 'submit'])
    parser.add_argument('--config', default=Path(__file__).with_name('ensemble.json'), type=Path)
    args = parser.parse_args()
    report(args.config) if args.action == 'report' else submit(args.config)
