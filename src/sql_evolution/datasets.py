"""Immutable, role-separated datasets and reproducible task/database splits."""
import hashlib
import json
import random
import re
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def solver_task(task):
    return {k: task[k] for k in ('instance_id', 'db', 'question', 'external_knowledge') if k in task}


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', value):
        raise ValueError('Unsafe task ID')
    return value


def make_split(tasks, seed=42, fraction=.8, mode='task'):
    if not 0 < fraction < 1 or mode not in ('task', 'database'):
        raise ValueError('Invalid split policy')
    tasks = sorted(map(solver_task, tasks), key=lambda t: t['instance_id'])
    ids = [safe_id(t['instance_id']) for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate task IDs')
    units = ids[:] if mode == 'task' else sorted({t['db'] for t in tasks})
    if len(units) < 2:
        raise ValueError('Split needs at least two units')
    random.Random(seed).shuffle(units)
    selected = set(units[:max(1, min(len(units)-1, int(len(units)*fraction)))])
    train = [t for t in tasks if (t['instance_id'] if mode == 'task' else t['db']) in selected]
    holdout = [t for t in tasks if t not in train]
    value = dict(seed=seed, mode=mode, fraction=fraction, train=train, holdout=holdout)
    return dict(value, sha256=digest(value))


def make_gepa_split(tasks, seed, fraction, validation_fraction):
    original = make_split(tasks, seed, fraction, 'task')
    train = original['train']
    if len(train) < 2 or not 0 < validation_fraction < 1:
        raise ValueError('GEPA requires nonempty train, valset and holdout')
    validation_seed = int(digest(['validation', seed])[:16], 16)
    ids = [t['instance_id'] for t in train]
    random.Random(validation_seed).shuffle(ids)
    count = max(1, min(len(ids) - 1, int(len(ids) * validation_fraction)))
    selected = set(ids[:count])
    subsets = {
        'train_initial': [t for t in train if t['instance_id'] not in selected],
        'valset': [t for t in train if t['instance_id'] in selected],
        'holdout': original['holdout'],
    }
    membership = {k: [t['instance_id'] for t in rows] for k, rows in subsets.items()}
    combined = [i for ids in membership.values() for i in ids]
    if (not all(membership.values()) or len(set(combined)) != len(combined)
            or set(combined) != {t['instance_id'] for t in tasks}):
        raise ValueError('Invalid GEPA split membership')
    value = dict(seed=seed, mode='task', fraction=fraction, validation_seed=validation_seed,
                 validation_fraction=validation_fraction, original_split_sha256=original['sha256'],
                 **subsets, ids=membership, ids_sha256={k: digest(v) for k, v in membership.items()},
                 dataset_sha256={k: digest(v) for k, v in subsets.items()})
    return dict(value, sha256=digest(value))


def snapshot(tasks, references=None, provenance=None):
    tasks = [solver_task(t) for t in tasks]
    ids = [safe_id(t['instance_id']) for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate snapshot IDs')
    references = references or {}
    provenance = provenance or {i: {'source': 'original'} for i in ids}
    if set(provenance) != set(ids) or not set(references) <= set(ids):
        raise ValueError('Snapshot membership mismatch')
    for i in references:
        if provenance[i].get('review_status') != 'admitted':
            raise ValueError('Only admitted synthetic references may enter train')
    value = dict(tasks=tasks, references=references, provenance=provenance)
    return dict(value, sha256=digest(value))


def persist_snapshot(root, value):
    path = Path(root) / (value['sha256'] + '.json')
    if path.exists() and read(path) != value:
        raise ValueError('Immutable dataset collision')
    save(path, value)
    return path
