import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import TensorDataset


TASKS = ('AD_NC', 'AD_MCI', 'MCI_NC', 'ASD_NC')


@dataclass(frozen=True)
class Pair:
    fc: Path
    sc: Path


def index_files(folder):
    files = {}
    for item in folder.iterdir():
        if not item.is_file() or item.suffix.lower() not in ('.mat', '.npy'):
            continue
        if item.stem in files:
            raise ValueError(f'Duplicate ID {item.stem} in {folder}')
        files[item.stem] = item
    if not files:
        raise ValueError(f'No subject matrices found in {folder}')
    return files


def paired(root):
    f, s = index_files(root / 'FC'), index_files(root / 'SC')
    missing = f.keys() ^ s.keys()
    if missing:
        raise ValueError(f'{root} has unpaired subjects: {sorted(missing)[:5]}')
    return {sid: Pair(f[sid], s[sid]) for sid in sorted(f)}


def read_array(path, variable):
    if path.suffix.lower() == '.mat':
        content = loadmat(path)
        arrays = {k.lower(): arr for k, arr in content.items()
                  if not k.startswith('__') and isinstance(arr, np.ndarray)
                  and arr.dtype.kind in 'biuf' and arr.ndim == 2 and min(arr.shape) > 1}
        if variable.lower() in arrays:
            a = arrays[variable.lower()]
        elif len(arrays) == 1:
            a, = arrays.values()
        else:
            raise ValueError(f'{path} needs a matrix named {variable}')
    else:
        a = np.load(path, allow_pickle=False)
    if a.ndim != 2 or min(a.shape) < 2 or a.dtype.kind not in 'biuf' or not np.isfinite(a).all():
        raise ValueError(f'{path} must contain a finite real matrix')
    return a


def load_pair(pair, bold):
    f = read_array(pair.fc, 'BOLD' if bold else 'FC')
    s = read_array(pair.sc, 'SC')
    if bold:
        if np.any(f.std(axis=0) == 0):
            raise ValueError(f'Constant ROI time series in {pair.fc}')
        f = np.corrcoef(f.T)
    if s.shape != f.shape or f.shape[0] != f.shape[1]:
        raise ValueError(f'{pair.fc}: FC {f.shape} and SC {s.shape} must be matching square matrices')
    if not np.isfinite(f).all() or np.abs(f).max() > 1.0001:
        raise ValueError(f'{pair.fc}: expected Pearson FC, use --bold for a time series')
    return torch.from_numpy(f.astype('float32')), torch.from_numpy(s > 0).float()


def tensors(pairs, bold, regions=None):
    fc, sc = [], []
    for pair in pairs:
        f, s = load_pair(pair, bold)
        if regions is None:
            regions = f.size(0)
        if f.size(0) != regions:
            raise ValueError(f'ROI count mismatch for {pair.fc}: expected {regions}, got {f.size(0)}')
        fc.append(f)
        sc.append(s)
    return torch.stack(fc), torch.stack(sc)


def unlabeled(roots, bold=False):
    roots = [p.resolve() for p in roots]
    if len(roots) != len(set(roots)):
        raise ValueError('A cohort was passed twice')
    samples = [sample for root in roots for sample in paired(root).values()]
    if len(samples) < 2:
        raise ValueError('Need at least two subjects for contrastive learning')
    return TensorDataset(*tensors(samples, bold), torch.arange(len(samples)))


def target(root, task):
    files = paired(root)
    labels = {}
    with (root / 'labels.csv').open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = {x.strip().lower(): x for x in reader.fieldnames or []}
        id_column = fields.get('subject_id') or fields.get('id')
        if not id_column or 'label' not in fields:
            raise ValueError('Expected subject_id,label columns in labels.csv')
        for row in reader:
            sid = (row[id_column] or '').strip()
            label = (row[fields['label']] or '').strip().upper()
            if not sid or sid in labels or not label:
                raise ValueError(f'Missing label/ID or repeated ID near line {reader.line_num}')
            labels[sid] = label
    if files.keys() != labels.keys():
        raise ValueError('labels.csv IDs differ from FC/SC filenames')
    positive, negative = task.split('_')
    groups = set(labels.values())
    if groups == {'0', '1'}:
        return files, {sid: int(labels[sid]) for sid in files}
    allowed = {'ASD', 'NC'} if positive == 'ASD' else {'AD', 'MCI', 'NC'}
    if not {positive, negative} <= groups <= allowed:
        raise ValueError(f'Cannot select {task} from labels {sorted(groups)}')
    selected = {sid: int(labels[sid] == positive) for sid in files
                if labels[sid] in (positive, negative)}
    return files, selected
