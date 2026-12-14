import h5py
import numpy as np
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler, normalize
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, TensorDataset


DATASETS = {
    '10x1kpbmc': ('10X1kpbmc.h5ad', ['X', 'obsm/protein'], 'obs/cell_type', ['logged_rna', 'protein']),
    'gse100866': ('GSE100866.h5', ['X1', 'X2'], 'Y', ['rna', 'protein']),
    'gse148665': ('GSE148665.h5ad', ['X', 'obsm/protein'], 'obs/cell_type', ['logged_rna', 'protein']),
    'paired_seq_cell_mix': ('paired_seq_cell_mix.h5', ['rna', 'atac'], 'labels', ['rna', 'atac']),
    '10x_multiomics_3k': ('10XMultiomics_pbmc_3k_granulocyte_plus.h5', ['X1', 'X2'], 'Y', ['rna', 'atac']),
    'bmnc_3k': ('BMNC-3K.h5', ['X1', 'X2'], 'Y', ['rna', 'protein']),
    'share_seq_mouse_brain': ('share_seq_mouse_brain.h5', ['rna', 'atac'], 'labels', ['rna', 'atac']),
    'spector': ('spector.h5', ['X1', 'X2'], 'Y', ['rna', 'protein']),
    'bmnc_5k': ('BMNC-5K.h5', ['X1', 'X2'], 'Y', ['rna', 'protein']),
    'pbmc5k': ('PBMC5K.h5', ['X1', 'X2'], 'Y', ['rna', 'protein']),
    'gse156478_control': ('GSE156478_Control.h5ad', ['X', 'obsm/atac'], 'obs/cell_type', ['logged_rna', 'atac']),
    'gsm5123951': ('GSM5123951.h5ad', ['X', 'obsm/atac', 'obsm/protein'], 'obs/cell_type',
                   ['logged_rna', 'atac', 'protein']),
}


def _vector(values):
    values = np.asarray(values)
    if values.ndim == 1 or (values.ndim == 2 and 1 in values.shape):
        return values.reshape(-1)
    raise ValueError('Expected a label vector.')


def _read_labels(node):
    if isinstance(node, h5py.Group):
        codes = _vector(node['codes'][()])
        categories = _read_labels(node['categories'])
        if codes.dtype.kind not in 'iu' or np.any(codes < 0) or np.any(codes >= len(categories)):
            raise ValueError('Missing or invalid categorical labels.')
        if len(np.unique(categories)) != len(categories):
            raise ValueError('Category names must be distinct.')
        return categories[codes]
    if h5py.check_string_dtype(node.dtype) is not None:
        values = _vector(node.asstr()[()]).astype(str)
        if any(not value.strip() for value in values):
            raise ValueError('Empty labels.')
        return values
    values = _vector(node[()])
    if values.dtype.kind not in 'biuf' or not np.isfinite(values).all():
        raise ValueError('Labels must be finite numbers or strings.')
    return values


def _read_matrix(node):
    if isinstance(node, h5py.Dataset):
        if node.ndim != 2 or min(node.shape) < 1 or node.dtype.kind not in 'biuf':
            raise ValueError(f'{node.name} must be a nonempty numeric cell-by-feature matrix.')
        return sparse.csr_matrix(node.astype('float32')[:])
    shape = np.asarray(node.attrs['shape'] if 'shape' in node.attrs else node['shape'][()])
    if shape.shape != (2,) or shape.dtype.kind not in 'iu' or np.any(shape <= 0):
        raise ValueError(f'Invalid shape for {node.name}.')
    encoding = node.attrs.get('encoding-type', node.attrs.get('format', 'csr'))
    if isinstance(encoding, bytes):
        encoding = encoding.decode()
    encoding = encoding.lower()
    if encoding not in ('csr', 'csr_matrix', 'csc', 'csc_matrix'):
        raise ValueError(f'Unsupported sparse encoding {encoding}.')
    if node['data'].dtype.kind not in 'biuf':
        raise ValueError('Sparse values must be numeric.')
    values = node['data'].astype('float32')[:]
    indices, indptr = node['indices'][:], node['indptr'][:]
    constructor = sparse.csc_matrix if encoding.startswith('csc') else sparse.csr_matrix
    if (indices.dtype.kind not in 'iu' or indptr.dtype.kind not in 'iu'
            or indptr.ndim != 1 or not indptr.size or indptr[-1] != len(values)):
        raise ValueError(f'Invalid sparse indices for {node.name}.')
    matrix = constructor((values, indices, indptr), shape=tuple(shape))
    matrix.check_format(full_check=True)
    return matrix.tocsr()


def _preprocess(x, kind):
    if not np.isfinite(x.data).all():
        raise ValueError('Non-finite input features.')
    if kind == 'prepared':
        return x.toarray()
    if np.any(x.data < 0):
        raise ValueError('Expected nonnegative values. For transformed features use prepared.')
    if kind == 'rna':
        x = normalize(x, norm='l1', axis=1) * 10000
        x.data = np.log1p(x.data)
    elif kind == 'protein':
        x.data = np.log1p(x.data)
    elif kind == 'atac':
        x = normalize(x, norm='l1', axis=1)
        idf = np.log1p(x.shape[0] / (1 + np.asarray((x > 0).sum(axis=0)).ravel()))
        x = x.multiply(idf).tocsr()
    elif kind != 'logged_rna':
        raise ValueError(f'Unknown modality type {kind}.')

    mean = np.asarray(x.mean(axis=0)).ravel()
    variance = np.asarray(x.multiply(x).mean(axis=0)).ravel() - mean ** 2
    available = np.flatnonzero(variance > 0)
    if not len(available):
        raise ValueError('Modality has no variable features.')
    limit = 10000 if kind == 'atac' else 2000
    order = np.argsort(-variance[available], kind='stable')[:limit]
    x = x[:, np.sort(available[order])]
    if x.shape[1] > 50:
        x = TruncatedSVD(n_components=min(50, x.shape[0] - 1), random_state=0, n_iter=7).fit_transform(x)
    else:
        x = x.toarray()
    features = StandardScaler().fit_transform(x).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError('Non-finite preprocessed features.')
    return features


def load_data(path, modality_keys, label_key, kinds):
    keys = [key.strip('/') for key in modality_keys]
    if len(keys) < 2 or not all(keys) or len(set(keys)) != len(keys) or len(keys) != len(kinds):
        raise ValueError('Provide at least two distinct modality keys and one type per key.')
    with h5py.File(path, 'r') as handle:
        values = _read_labels(handle[label_key])
        if len(values) < 2:
            raise ValueError('At least two cells are required.')
        prepared = all(kind == 'prepared' for kind in kinds)
        names, labels = np.unique(values if prepared else values.astype(str), return_inverse=True)
        if prepared and values.dtype.kind in 'iu' and 'label_names' in handle:
            categories = _read_labels(handle['label_names'])
            if np.array_equal(names, np.arange(len(categories))):
                names = categories
        views = []
        for key, kind in zip(keys, kinds):
            matrix = _read_matrix(handle[key])
            if matrix.shape[0] != len(labels):
                raise ValueError(f'{key} and the labels must contain the same cells in the same order.')
            features = _preprocess(matrix, kind)
            views.append(torch.from_numpy(np.ascontiguousarray(features)))
    return TensorDataset(*views, torch.as_tensor(labels, dtype=torch.long)), names.astype(str)


class _MergeSingletonBatchSampler(BatchSampler):
    def __iter__(self):
        batches = super().__iter__()
        previous = next(batches)
        for batch in batches:
            if len(batch) == 1:
                previous += batch
            else:
                yield previous
                previous = batch
        yield previous

    def __len__(self):
        return super().__len__() - 1


def make_loader(dataset, batch_size):
    if batch_size < 2:
        raise ValueError('Batch size must be at least two.')
    if len(dataset) > batch_size and len(dataset) % batch_size == 1:
        sampler = _MergeSingletonBatchSampler(RandomSampler(dataset), batch_size, drop_last=False)
        return DataLoader(dataset, batch_sampler=sampler)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)
