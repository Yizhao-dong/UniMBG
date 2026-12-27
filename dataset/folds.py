"""Read frozen ID assignments. No subject is reassigned during training."""
import hashlib
import json
from pathlib import Path


PRESETS = Path(__file__).resolve().parents[1] / 'runs' / 'cv_inputs'
LEGACY_PLAN_DIR = 'folds_pm1'


def preset(task):
    return PRESETS / task.replace('_', '')


def default_plan(root, task):
    """Read task-specific splits under the cohort, with a legacy single-task fallback."""
    plan = root / 'folds' / task
    if plan.parent.exists():
        return plan

    base = preset(task)
    legacy_root = base if root.resolve() == (base / 'data').resolve() else root
    legacy = legacy_root / LEGACY_PLAN_DIR
    return legacy if legacy.exists() else plan


def label_signature(labels):
    # Stable under CSV reordering and moving the cohort to another directory.
    return hashlib.sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest()


def _unique_keys(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError('Duplicate split key in JSON')
    return data


def validate_round(folds, labels, k, seed):
    """Validate a complete binary partition without imposing fold sizes or class ratios."""
    if k < 2:
        raise ValueError('At least two folds are required')
    if not isinstance(folds, list) or len(folds) != k:
        raise ValueError(f'Expected {k} folds at seed {seed}')
    ids, seen = set(labels), set()
    for i, pair in enumerate(folds):
        where = f'seed {seed}, fold {i + 1}'
        if (not isinstance(pair, list) or len(pair) != 2 or
                any(not isinstance(group, list) or not all(isinstance(s, str) for s in group)
                    for group in pair)):
            raise ValueError(f'Expected [train IDs, test IDs] at {where}')
        train, test = pair
        tr, te = set(train), set(test)
        if (len(tr) != len(train) or len(te) != len(test) or tr & te or tr | te != ids):
            raise ValueError(f'Invalid training/test partition at {where}')
        if seen & te:
            raise ValueError(f'Repeated test subject at {where}')
        for split, group in (('training', tr), ('test', te)):
            if {labels[s] for s in group} != {0, 1}:
                raise ValueError(f'Both binary classes are required in the {split} set at {where}')
        seen.update(te)
    if seen != ids:
        raise ValueError(f'Incomplete test coverage at seed {seed}')


def _load(path):
    raw = path.read_bytes()
    saved = json.loads(raw, object_pairs_hook=_unique_keys)
    if not isinstance(saved, dict):
        raise ValueError(f'Expected a split object in {path}')
    return saved, raw


def read_plan(path, task, labels, folds, first, repeats=1):
    """Load one file per seed. Legacy seed -> folds JSON is accepted explicitly."""
    if path is None or not path.exists():
        raise FileNotFoundError(f'Missing fixed folds: {path}. Provide --split-plan DIR.')
    if repeats < 1:
        raise ValueError('At least one round is required')
    plans, digests = {}, {}
    signature = label_signature(labels)
    initial = path / 'fold_1.json' if path.is_dir() else path
    saved, raw = _load(initial)
    base = saved.get('split_seed')
    if path.is_dir() and (type(base) is not int or first < base):
        raise ValueError(f'Check the first split seed in {initial}')
    for seed in range(first, first + repeats):
        src = path / f'fold_{seed - base + 1}.json' if path.is_dir() else path
        if src != initial:
            saved, raw = _load(src)
        if 'folds' in saved:
            if (saved.get('task') != task or saved.get('split_seed') != seed
                    or saved.get('cohort_signature') != signature):
                raise ValueError(f'Split task, seed or cohort mismatch in {src}')
            part = saved['folds']
        elif str(seed) in saved:
            part = saved[str(seed)]
        else:
            raise ValueError(f'No saved split for seed {seed} in {src}')
        validate_round(part, labels, folds, seed)
        plans[seed] = part
        digests[seed] = hashlib.sha256(raw).hexdigest()
    return plans, digests


def save_rounds(directory, task, labels, plans, digests, method='fixed_file'):
    """Save one complete, independently replayable file per repeat."""
    directory.mkdir(parents=True, exist_ok=False)
    for number, (seed, folds) in enumerate(plans.items(), 1):
        info = dict(task=task, split_seed=seed, cohort_signature=label_signature(labels),
                    source_sha256=digests[seed], method=method, folds=folds)
        with (directory / f'fold_{number}.json').open('x', encoding='utf8') as f:
            json.dump(info, f, indent=2)
            f.write('\n')
