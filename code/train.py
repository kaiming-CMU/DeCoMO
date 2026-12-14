import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from dataset import DATASETS, load_data, make_loader
from evaluation import configure, file_hash, fit_kmeans, infer, scores, select_prediction
from losses import objective
from model import DeCoMO


@torch.no_grad()
def initialize_prototypes(model, loader, device):
    model.eval()
    features = []
    for batch in loader:
        views = [x.to(device) for x in batch[:-1]]
        features.append(model.embed(views).cpu().numpy())
    kmeans = fit_kmeans(np.concatenate(features), model.latent_disc_dim, n_init=20, seed=0)
    model.cluster_prototypes.copy_(torch.from_numpy(kmeans.cluster_centers_))
    model.train()


def fit(model, dataset, device, args):
    loader = make_loader(dataset, args.batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    model.train()
    for epoch in range(args.epochs):
        model.temperature = 2.0 - 1.5 * (epoch / max(args.epochs - 1, 1))
        if epoch == args.pretrain_epochs:
            initialize_prototypes(model, loader, device)
        joint = epoch >= args.pretrain_epochs
        total = 0.0
        for batch in loader:
            views = [x.to(device) for x in batch[:-1]]
            optimizer.zero_grad()
            loss = objective(model, views, joint, args.lambda1, args.lambda2, args.lambda3, args.alpha)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss at epoch {epoch + 1}.')
            loss.backward()
            optimizer.step()
            total += loss.item()
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
            phase = 'joint' if joint else 'pretrain'
            print(f'Epoch {epoch + 1}/{args.epochs}  {phase}  loss={total / len(loader):.4f}', flush=True)


def save_json(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def train(dataset, label_names, data, name, seed, output, args):
    device = configure(args.device, seed)
    dimensions = [x.size(1) for x in dataset.tensors[:-1]]
    settings = dict(view_dims=dimensions, n_clusters=len(label_names), z_variables=args.z_variables)
    model = DeCoMO(**settings).to(device)
    print(f'{name}  cells={len(dataset)}  dimensions={dimensions}  seed={seed}  device={device}', flush=True)
    fit(model, dataset, device, args)
    features, q = infer(model, dataset, args.batch_size)
    labels = dataset.tensors[-1].numpy()
    method, prediction, centers = select_prediction(features, q, labels, seed)
    metrics = scores(labels, prediction)
    result = dict(dataset=name, seed=seed, selected_method=method, metrics=metrics)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        'dataset': name, 'seed': seed, 'model_args': settings,
        'state_dict': model.state_dict(), 'temperature': model.temperature,
        'training': {key: getattr(args, key) for key in
                     ('epochs', 'pretrain_epochs', 'batch_size', 'lr', 'lambda1', 'lambda2', 'lambda3', 'alpha')},
        'data': dict(data, path=os.path.relpath(data['path'], output)),
        'inference': dict(batch_size=args.batch_size, selected_method=method, kmeans_centers=centers),
        'reference': dict(predictions={method: torch.from_numpy(prediction)}, metrics=metrics),
    }
    torch.save(checkpoint, output / 'checkpoint.pt')
    np.savez_compressed(output / 'clustering.npz', embedding=features, predictions=prediction,
                        labels=labels, label_names=label_names)
    save_json(output / 'metrics.json', result)
    print('  '.join(f'{key}={value:.4f}' for key, value in metrics.items()), flush=True)
    return result


def run(args):
    if args.dataset:
        name = args.dataset
        filename, keys, label_key, kinds = DATASETS[name]
        path = args.data_dir / filename
    else:
        path, kinds, label_key = args.data_path, args.kinds, args.label_key or 'Y'
        name = path.stem
        keys = args.modality_keys or [f'X{i + 1}' for i in range(len(kinds))]
    if not path.is_file():
        raise FileNotFoundError(f'Input file not found: {path}')
    data = dict(path=path, sha256=file_hash(path), modality_keys=keys, label_key=label_key, kinds=kinds)
    output = args.output / name
    with threadpool_limits(limits=4):
        dataset, names = load_data(path, keys, label_key, kinds)
        results = [train(dataset, names, data, name, seed, output / f'seed_{seed:02d}', args)
                   for seed in args.seed]
    if len(results) > 1:
        top = sorted(results, key=lambda row: (-row['metrics']['ACC'], row['seed']))[:2]
        summary = {'seeds': [row['seed'] for row in top], 'metrics': {}}
        for key in top[0]['metrics']:
            values = [row['metrics'][key] for row in top]
            summary['metrics'][key] = dict(mean=float(np.mean(values)), std=float(np.std(values, ddof=1)))
        save_json(output / 'summary.json', summary)
        print('Selected seeds', *summary['seeds'])
        for key, values in summary['metrics'].items():
            print(f"{key}={values['mean']:.4f} ± {values['std']:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description='Train DeCoMO on paired single-cell modalities.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--dataset', choices=DATASETS)
    source.add_argument('--data-path', type=Path)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--modality-keys', nargs='+')
    parser.add_argument('--kinds', nargs='+', choices=['rna', 'logged_rna', 'atac', 'protein', 'prepared'])
    parser.add_argument('--label-key')
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--seed', type=int, nargs='+', default=[1])
    parser.add_argument('--device', default='auto')
    parser.add_argument('--epochs', type=int, default=250, help='Total epochs including pretraining')
    parser.add_argument('--pretrain-epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--z-variables', type=int, default=10)
    parser.add_argument('--lambda1', type=float, default=1.0)
    parser.add_argument('--lambda2', type=float, default=1.0)
    parser.add_argument('--lambda3', type=float, default=1.0)
    parser.add_argument('--alpha', type=float, default=0.1)
    args = parser.parse_args()
    if args.data_path and not args.kinds:
        parser.error('Specify --kinds for each modality when using --data-path.')
    if args.dataset and (args.kinds or args.modality_keys or args.label_key):
        parser.error('Use --data-path to specify custom keys or modality types.')
    if not 0 <= args.pretrain_epochs < args.epochs:
        parser.error('Require 0 <= pretrain-epochs < epochs.')
    if args.batch_size < 2 or args.z_variables < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error('Require batch-size >= 2, z-variables >= 1 and a positive finite learning rate.')
    if any(not np.isfinite(v) or v < 0 for v in (args.lambda1, args.lambda2, args.lambda3, args.alpha)):
        parser.error('Loss weights must be finite and nonnegative.')
    if len(set(args.seed)) != len(args.seed) or any(s < 0 or s >= 2**32 for s in args.seed):
        parser.error('Seeds must be distinct unsigned 32-bit integers.')
    return args


if __name__ == '__main__':
    run(parse_args())
