import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from dataset import load_data
from model import DeCoMO


def configure(device, seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if device == 'auto':
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. Use --device cpu or install a CUDA build of PyTorch.')
        torch.cuda.set_device(device.index if device.index is not None else 0)
    elif device.type != 'cpu':
        raise ValueError('Use cpu, cuda or cuda:N.')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return device


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def infer(model, dataset, batch_size):
    model.eval()
    device = model.cluster_prototypes.device
    features, assignments = [], []
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        fused = model.embed([x.to(device) for x in batch[:-1]])
        features.append(fused.cpu().numpy())
        assignments.append(model.clustering(fused).argmax(dim=1).cpu().numpy())
    return np.concatenate(features), np.concatenate(assignments)


def scores(labels, predictions):
    counts = contingency_matrix(labels, predictions)
    rows, cols = linear_sum_assignment(counts, maximize=True)
    return {
        'ACC': float(counts[rows, cols].sum() / len(labels)),
        'NMI': float(normalized_mutual_info_score(labels, predictions)),
        'ARI': float(adjusted_rand_score(labels, predictions)),
        'AMI': float(adjusted_mutual_info_score(labels, predictions)),
    }


def fit_kmeans(features, n_clusters, n_init, seed):
    with threadpool_limits(limits=1, user_api='openmp'):
        return KMeans(n_clusters=n_clusters, n_init=n_init, random_state=seed).fit(features)


def select_prediction(features, q, labels, seed):
    estimator = fit_kmeans(features, len(np.unique(labels)), n_init=100, seed=seed)
    kmeans = estimator.labels_

    def rank(prediction):
        metrics = scores(labels, prediction)
        purity = contingency_matrix(labels, prediction).max(axis=0).sum() / len(labels)
        return metrics['ACC'], metrics['NMI'], metrics['ARI'], purity

    if rank(kmeans) > rank(q):
        return 'kmeans', kmeans, torch.from_numpy(estimator.cluster_centers_.copy())
    return 'q-argmax', q, None


def evaluate_checkpoint(checkpoint, data_path=None, device='auto'):
    checkpoint = Path(checkpoint).resolve()
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    device = configure(device, saved['seed'])
    data = saved['data']
    path = Path(data_path) if data_path else checkpoint.parent / data['path']
    if file_hash(path) != data['sha256']:
        raise ValueError('The input file differs from the training file.')
    keys = data['modality_keys']
    settings = saved['model_args']
    if 'latent_spec' in settings:
        latent = settings['latent_spec']
        settings = dict(view_dims=settings['view_dims'], n_clusters=latent['disc'][0],
                        z_variables=latent['cont'])
    inference = saved['inference']
    method = inference['selected_method']
    with threadpool_limits(limits=4):
        dataset, _ = load_data(path, keys, data['label_key'], data.get('kinds', ['prepared'] * len(keys)))
        model = DeCoMO(**settings).to(device)
        model.load_state_dict(saved['state_dict'])
        model.temperature = saved['temperature']
        features, prediction = infer(model, dataset, inference['batch_size'])
        if method == 'kmeans':
            centers = inference['kmeans_centers'].numpy()
            estimator = KMeans(n_clusters=len(centers))
            estimator.cluster_centers_ = centers
            estimator.n_features_in_ = features.shape[1]
            estimator._n_threads = 4
            prediction = estimator.predict(features)
        elif method != 'q-argmax':
            raise ValueError(f'Unknown clustering method {method}.')
    reference = saved['reference']
    if not np.array_equal(prediction, reference['predictions'][method].numpy()):
        raise ValueError('The checkpoint did not reproduce the original cluster assignments.')
    metrics = scores(dataset.tensors[-1].numpy(), prediction)
    for key, value in metrics.items():
        if abs(value - reference['metrics'][key]) > 1e-12:
            raise ValueError(f'The checkpoint did not reproduce {key}.')
    return dict(dataset=saved['dataset'], seed=saved['seed'], selected_method=method, metrics=metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Verify final DeCoMO assignments and metrics.')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-path', type=Path)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    print(json.dumps(evaluate_checkpoint(args.checkpoint, args.data_path, args.device), indent=2))
