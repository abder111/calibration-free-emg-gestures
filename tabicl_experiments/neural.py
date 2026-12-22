"""Small tabular neural ensemble with signal-feature dropout and training-only augmentation."""

import argparse
from time import perf_counter

import numpy as np
import torch
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from model import CLASSES, OUTPUT, Data, extract, individual_features, read_groups, score_cv


class Network(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.first = nn.Sequential(nn.Dropout(dropout / 2), nn.Linear(width, 192), nn.LayerNorm(192), nn.GELU())
        self.hidden = nn.Sequential(nn.Dropout(dropout), nn.Linear(192, 192), nn.LayerNorm(192), nn.GELU())
        self.last = nn.Sequential(nn.Dropout(dropout), nn.Linear(192, 96), nn.LayerNorm(96), nn.GELU(), nn.Linear(96, 6))

    def forward(self, x):
        stem = self.first(x)
        return self.last(stem + self.hidden(stem))


def inputs(data, mode):
    if mode == 'batch':
        return np.column_stack([data.scaled, data.new]).astype(np.float32)
    if mode == 'shape':
        return data.raw[:, 19 * 36:]
    return data.raw


def fit(x, y, seed, mode):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    norm = RobustScaler(quantile_range=(10, 90)).fit(x)
    v = torch.from_numpy(np.ascontiguousarray(np.clip(norm.transform(x), -3.5, 3.5), dtype=np.float32))
    logits = Network(x.shape[1], .23 if mode == 'batch' else .30)
    opt = torch.optim.AdamW(logits.parameters(), lr=.0012, weight_decay=.012)
    last = Network(x.shape[1], .23 if mode == 'batch' else .30)
    last.load_state_dict(logits.state_dict())
    labels = torch.from_numpy(y.astype(np.int64))
    pools = [np.flatnonzero(y == label) for label in range(6)]
    batch = 192
    epochs = 30
    for ep in range(epochs):
        logits.train()
        opt.param_groups[0]['lr'] = .0011 * (.12 + .88 * (1 + np.cos(np.pi * ep / epochs)) / 2)
        for _ in range((len(x) + batch - 1) // batch):
            nominal = rng.choice(6, size=batch, p=[.27, .146, .146, .146, .146, .146])
            idx = np.array([rng.choice(pools[label]) for label in nominal])
            second = np.array([rng.choice(pools[label]) for label in nominal])
            a = v[idx]
            # Interpolate windows from the same labelled class so the model puts less weight on personal signal style.
            alpha = torch.from_numpy(rng.beta(.5, 2.8, size=(batch, 1)).astype(np.float32))
            mixed = torch.lerp(a, v[second], alpha)
            mixed = mixed * (1 + .13 * torch.randn(batch, 1)) + .065 * torch.randn_like(mixed)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(logits(mixed), labels[idx], label_smoothing=.04)
            loss.backward()
            opt.step()
            with torch.no_grad():
                for target, source in zip(last.parameters(), logits.parameters()):
                    target.lerp_(source, .021)
    last.eval()
    return norm, last


def predict(fitted, inputs):
    norm, net = fitted
    x = torch.from_numpy(np.ascontiguousarray(np.clip(norm.transform(inputs), -3.5, 3.5), dtype=np.float32))
    with torch.inference_mode():
        return (net(x) / 1.15).softmax(dim=1).numpy()


def fit_and_predict(train, allow, target, mask, modes, seeds):
    select = allow & (np.abs(train.offset) <= .31)
    result, states = {}, {}
    for mode in modes:
        x = inputs(train, mode)[select]
        q = inputs(target, mode)[mask]
        trained = [fit(x, train.labels[select], sd, mode) for sd in seeds]
        result[mode] = np.mean([predict(net, q) for net in trained], axis=0)
        states[mode] = trained
    return result, states


def run(action, modes):
    train = Data('train')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    allow = np.ones(len(train.file), dtype=bool)
    if action == 'submit':
        test = Data('test')
        result, states = fit_and_predict(train, allow, test, test.center, modes, [520, 721, 802])
        np.savez(OUTPUT / 'test_neural.npz', action_id=test.ids, **result)
        weights = {}
        for mode, fitted in states.items():
            if mode != 'batch':
                weights[mode] = [{'center': normalizer.center_.tolist(), 'scale': normalizer.scale_.tolist(),
                                  'state': net.state_dict()} for normalizer, net in fitted]
        torch.save(weights, OUTPUT / 'live_neural.pt')
        return
    groups = read_groups()
    keys = np.array([groups[file] for file in train.file]) if action == 'group' else train.file
    p = {nm: np.full((len(train.file), 6), np.nan) for nm in modes}
    for fold in np.unique(keys):
        mask = (keys == fold) & train.center
        out, _ = fit_and_predict(train, keys != fold, train, mask, modes, [301, 519])
        for name, value in out.items():
            p[name][mask] = value
        print(f'fold={fold}, sessions={np.unique(train.file[mask]).tolist()}', flush=True)
    score_cv({k: v[train.center] for k, v in p.items()}, train.labels[train.center], train.file[train.center])
    np.savez(OUTPUT / f'neural_{action}.npz', labels=train.labels[train.center], files=train.file[train.center],
             **{k: v[train.center] for k, v in p.items()})


class LiveNeural:
    def __init__(self, path=OUTPUT / 'live_neural.pt'):
        self.weights = {}
        for mode, checkpoints in torch.load(path, weights_only=True).items():
            self.weights[mode] = []
            for weights in checkpoints:
                offset = np.asarray(weights['center'], dtype=np.float32)
                scale = np.asarray(weights['scale'], dtype=np.float32)
                net = Network(len(offset), .30)
                net.load_state_dict(weights['state'])
                net.eval()
                self.weights[mode].append((offset, scale, net))

    def predict_proba_window(self, emg, imu, imu_new=None):
        c, r, h, z, m, i = extract(emg, imu, imu_new)
        features = individual_features([v[None].astype(float) for v in (c, r, z)],
                                       [v[None].astype(float) for v in (h, m, i)])
        result = []
        with torch.inference_mode():
            for mode, rows in self.weights.items():
                x = features[:, 19 * 36:] if mode == 'shape' else features
                result.extend([(net(torch.from_numpy(np.clip((x - offset) / scale, -3.5, 3.5))) / 1.15)
                               .softmax(1).numpy()[0] for offset, scale, net in rows])
        return np.mean(result, axis=0)

    def predict_window(self, emg, imu, imu_new=None):
        return str(CLASSES[self.predict_proba_window(emg, imu, imu_new).argmax()])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['submit', 'group', 'session'])
    parser.add_argument('--modes', nargs='+', choices=['live', 'shape', 'batch'], default=['live', 'shape', 'batch'])
    args = parser.parse_args()
    tick = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        run(args.action, args.modes)
    print(f'{perf_counter() - tick:.1f} seconds', flush=True)
