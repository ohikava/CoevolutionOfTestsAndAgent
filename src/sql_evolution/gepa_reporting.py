"""Budget-aligned evaluation of frozen GEPA version artifacts."""

import csv
import random

from sql_evolution.accounting import collect, totals
from sql_evolution.artifacts import version_hash
from sql_evolution.datasets import digest, read, save, snapshot
from sql_evolution.generator import question_key
from sql_evolution.gepa_experiment import arm_dir, immutable, run_pairs
from sql_evolution.reporting import chart, paired, stability, write_csv


def budget_points(versions, budgets, trajectory):
    points = []
    for budget in budgets:
        eligible = [v for v in versions if v['training']['cost_usd'] is not None
                    and v['training']['cost_usd'] <= budget]
        best = max(eligible, key=lambda v: (v['valset_accuracy'], -v['candidate_id']), default=None)
        uncertain = any(v['training']['cost_usd'] is None and v['training']['known_cost_usd'] <= budget
                        and (best is None or (v['valset_accuracy'], -v['candidate_id']) >
                             (best['valset_accuracy'], -best['candidate_id']))
                        for v in versions)
        status = 'unknown_cost' if uncertain else 'available' if best else 'no_version_within_budget'
        points.append({'budget_usd': budget, 'status': status,
                       'search_ended_before_point': trajectory['training']['cost_usd'] is not None
                       and trajectory['training']['cost_usd'] < budget,
                       'stop_reason': trajectory['reason'],
                       'candidate_id': best['candidate_id'] if best and not uncertain else None})
    return points


def freeze_plan(experiment, splits, plans):
    frozen = []
    for plan in plans:
        root = arm_dir(experiment.root, plan)
        trajectory = read(root/'trajectory.json')
        versions = []
        for idx, sha in sorted(trajectory['candidates'].items(), key=lambda item: int(item[0])):
            version = read(root/'versions'/f'{int(idx):04d}.json')
            if digest(version) != sha or version_hash(version['version']) != version['agent_hash']:
                raise ValueError('Frozen candidate artifact changed')
            versions.append(version)
        if not versions or versions[0]['candidate_id'] != 0:
            raise ValueError('Missing baseline candidate')
        points = budget_points(versions, experiment.cfg['budget_checkpoints_usd'], trajectory)
        selected = {0, *(p['candidate_id'] for p in points if p['candidate_id'] is not None)}
        frozen.append({**plan, 'split_sha256': splits[plan['split_seed']]['sha256'],
                       'trajectory_sha256': digest(trajectory), 'points': points,
                       'versions': {str(v['candidate_id']): v for v in versions if v['candidate_id'] in selected}})
    return frozen


async def evaluate_frozen(experiment, splits, frozen):
    if not experiment.state['training_frozen']:
        raise RuntimeError('Freeze all GEPA trajectories before holdout evaluation')

    async def evaluate_arm(arm):
        root = arm_dir(experiment.root, arm)
        split = splits[arm['split_seed']]
        if arm['split_sha256'] != split['sha256']:
            raise ValueError('Frozen holdout split changed')
        dataset = snapshot(split['holdout'])
        for version in arm['versions'].values():
            sha = version['agent_hash']
            target = root/'holdout'/sha
            result_path = target/'result.json'
            if result_path.exists():
                result = read(result_path)
                if result['agent_hash'] != sha or result['dataset_sha256'] != dataset['sha256'] or not result['score']['valid']:
                    raise ValueError('Saved GEPA holdout evaluation differs from the frozen plan')
                continue
            meta = {k: arm[k] for k in ('split_seed', 'replicate_id', 'arm', 'run_id')}
            meta.update(phase='checkpoint_holdout', split_hash=split['sha256'], holdout_version=sha,
                        iteration=version['iteration'])
            records, score = await experiment.batch(dataset, version['version'], target/'batch', meta)
            if not score['valid'] or {r['instance_id'] for r in records} != set(split['ids']['holdout']):
                raise RuntimeError('Invalid frozen holdout evaluation')
            immutable(result_path, dict(agent_hash=sha, dataset_sha256=dataset['sha256'], records=records, score=score))

    await run_pairs(frozen, evaluate_arm, max_parallel_pairs=experiment.cfg['max_parallel_pairs'])


def evaluate_stability(points, cfg):
    result = stability(points, cfg['holdout_target_accuracy'], cfg['min_stable_checkpoints'])
    result['stable_budget_usd'] = None
    if result['stability_status'] == 'established':
        for idx in range(len(points) - 1, -1, -1):
            if points[idx]['score']['accuracy'] < cfg['holdout_target_accuracy']:
                break
            result['stable_budget_usd'] = points[idx]['budget_usd']
    return result


def overlap_audit(root, arm, split):
    trajectory = read(root/'trajectory.json')
    dataset = read(root/'train-snapshots'/f"{trajectory['final_train_sha256']}.json")
    if digest({k: v for k, v in dataset.items() if k != 'sha256'}) != trajectory['final_train_sha256']:
        raise ValueError('Frozen train snapshot changed')
    held = {}
    for source in ('valset', 'holdout'):
        for task in split[source]:
            held.setdefault(question_key(task['question']), []).append((source, task['instance_id']))
    overlaps, audit = [], []
    for task in dataset['tasks']:
        i = task['instance_id']
        if i not in dataset['references']:
            continue
        for source, match in held.get(question_key(task['question']), []):
            overlaps.append({'synthetic_id': i, 'matched_set': source, 'matched_id': match})
        audit.append({'run_id': arm['run_id'], 'instance_id': i, 'question': task['question'], 'db': task['db'],
                      'reference_sql': dataset['references'][i]['reference_sql'],
                      'automated_decision': 'admitted', 'manual_decision': '', 'notes': ''})
    return overlaps, audit


def cluster_interval(pairs):
    """Resample each database once across every split and replicate."""
    if not pairs:
        return None
    clusters = {}
    full = []
    for index, rows in enumerate(pairs):
        full.append(sum(row['delta'] for row in rows) / len(rows))
        for row in rows:
            pair = clusters.setdefault(row['db'], {}).setdefault(index, [0, 0])
            pair[0] += row['delta']
            pair[1] += 1
    groups = [clusters[db] for db in sorted(clusters)]
    if len(groups) < 2:
        return None
    rng = random.Random(42)
    draws = []
    for _ in range(2000):
        sums = [0] * len(pairs)
        counts = [0] * len(pairs)
        for group in rng.choices(groups, k=len(groups)):
            for index, (score, size) in group.items():
                sums[index] += score
                counts[index] += size
        if all(counts):
            draws.append(sum(total / size for total, size in zip(sums, counts)) / len(pairs))
    draws.sort()
    return {'mean_pair_delta_accuracy': sum(full) / len(full), 'database_clusters': len(groups),
            'usable_draws': len(draws), 'confidence_interval_95': (
                [draws[int(.025 * len(draws))], draws[int(.975 * len(draws))]] if len(draws) >= 100 else None),
            'method': 'paired database-cluster bootstrap shared across all splits and repeats'}


def pair_at(left, right, db_by_id, seed, excluded):
    if left is None or right is None:
        return {'status': 'incomplete'}, []
    first, second = left['records'], right['records']
    if ({r['instance_id'] for r in first} != db_by_id.keys()
            or {r['instance_id'] for r in second} != db_by_id.keys()):
        raise ValueError('Holdout records do not cover the common task IDs')
    stats = paired(first, second, db_by_id, seed)
    if stats['status'] != 'complete':
        return stats, []
    stats['only_gepa'] = stats.pop('only_static')
    stats['only_gepa_dynamic'] = stats.pop('only_dynamic')
    second_by_id = {r['instance_id']: r['score'] for r in second}
    rows = [{'instance_id': i, 'db': db_by_id[i], 'gepa': r['score'],
             'gepa_dynamic': second_by_id[i], 'delta': second_by_id[i] - r['score'],
             'excluded_in_sensitivity': i in excluded} for r in first for i in (r['instance_id'],)]
    if excluded:
        filtered = [[r for r in arm if r['instance_id'] not in excluded] for arm in (first, second)]
        retained = set(db_by_id) - excluded
        stats['overlap_sensitivity'] = (pair_at(
            {'records': filtered[0]}, {'records': filtered[1]},
            {i: db_by_id[i] for i in retained}, seed, set())[0]
            if retained else {'status': 'empty_after_exclusion'})
    return stats, rows


def cost_by_phase(ledger, arm):
    records = [r for r in ledger if r.get('run_id') == arm['run_id']]
    return {phase: totals([r for r in records if r['phase'] == phase])
            for phase in sorted({r['phase'] for r in records})}


def report_pilot(experiment, frozen):
    ledger = collect(experiment.root)
    arms = []
    for arm in frozen:
        trajectory = read(arm_dir(experiment.root, arm)/'trajectory.json')
        admitted = trajectory['synthetic_admitted']
        arms.append({'run_id': arm['run_id'], **trajectory,
                     'cost_by_phase': cost_by_phase(ledger, arm), 'points': arm['points'],
                     'valset_baseline': arm['versions']['0']['valset_accuracy'],
                     'synthetic_reflected_fraction': trajectory['synthetic_reflected'] / admitted if admitted else None})
    result = {'status': 'complete', 'training_only': True, 'arms': arms}
    save(experiment.root/'summary.json', result)
    return result


def report(experiment, splits, frozen):
    root = experiment.root
    ledger = collect(root)
    arms, comparisons, per_task, audit_rows, series = {}, [], [], [], []
    for arm in frozen:
        directory = arm_dir(root, arm)
        trajectory = read(directory/'trajectory.json')
        if digest(trajectory) != arm['trajectory_sha256']:
            raise ValueError('Trajectory changed after freezing')
        split = splits[arm['split_seed']]
        overlaps, audit = overlap_audit(directory, arm, split)
        audit_rows.extend(audit)
        outputs = {}
        for candidate in arm['versions'].values():
            sha = candidate['agent_hash']
            outputs[candidate['candidate_id']] = read(directory/'holdout'/sha/'result.json')
        points, evaluations = [], []
        for point in arm['points']:
            candidate = arm['versions'].get(str(point['candidate_id']))
            output = outputs.get(point['candidate_id'])
            evaluations.append(output)
            points.append({**point, 'iteration': candidate['iteration'] if candidate else None,
                           'agent_hash': candidate['agent_hash'] if candidate else None,
                           'valset_accuracy': candidate['valset_accuracy'] if candidate else None,
                           'training': candidate['training'] if candidate else None,
                           'score': output['score'] if output else {'valid': False, 'accuracy': None}})
        arm_stability = evaluate_stability(points, experiment.cfg)
        by_phase = cost_by_phase(ledger, arm)
        arms[(arm['split_seed'], arm['replicate_id'], arm['arm'])] = (evaluations, {
            'run_id': arm['run_id'], **trajectory, 'baseline': {'valset_accuracy': arm['versions']['0']['valset_accuracy'],
                'training': arm['versions']['0']['training'], 'holdout': outputs[0]['score']},
            'holdout_cost': by_phase.get('checkpoint_holdout', totals([])),
            'cost_by_phase': by_phase,
            'points': points, 'overlaps': overlaps, **arm_stability,
            'unique_checkpoint_versions': len({p['agent_hash'] for p in points if p['agent_hash']}),
            'synthetic_solved_fraction': trajectory['synthetic_solved'] / trajectory['synthetic_admitted']
                if trajectory['synthetic_admitted'] else None,
            'synthetic_reflected_fraction': trajectory['synthetic_reflected'] / trajectory['synthetic_admitted']
                if trajectory['synthetic_admitted'] else None})
        series.append((arm['run_id'], [{**p, 'accuracy': p['score']['accuracy'],
                       'stable': p['budget_usd'] == arm_stability['stable_budget_usd']} for p in points]))

    primary_rows, stability_deltas = [], []
    budgets = experiment.cfg['budget_checkpoints_usd']
    for seed, split in splits.items():
        db_by_id = {t['instance_id']: t['db'] for t in split['holdout']}
        for replicate in range(experiment.cfg['replicates']):
            left, a = arms[(seed, replicate, 'gepa')]
            right, b = arms[(seed, replicate, 'gepa_dynamic')]
            excluded = {o['matched_id'] for arm in (a, b) for o in arm['overlaps'] if o['matched_set'] == 'holdout'}
            checkpoints = []
            for budget, pa, pb in zip(budgets, left, right, strict=True):
                stats, rows = pair_at(pa, pb, db_by_id, seed, excluded)
                checkpoints.append({'budget_usd': budget, **stats})
                per_task.extend({'split_seed': seed, 'replicate_id': replicate, 'budget_usd': budget, **r} for r in rows)
                if budget == budgets[-1] and rows:
                    primary_rows.append(rows)
            delta = None
            if all(arm['stability_status'] == 'established' for arm in (a, b)):
                delta = {'rounds': b['stable_iteration'] - a['stable_iteration'],
                         'cost_usd': b['training_cost_to_stability'] - a['training_cost_to_stability']}
                stability_deltas.append(delta)
            comparisons.append({'split_seed': seed, 'replicate_id': replicate, 'primary': checkpoints[-1],
                                'checkpoints': checkpoints, 'stability_delta': delta,
                                'overlap_excluded_ids': sorted(excluded)})

    audit_path = root/'semantic-audit.csv'
    if audit_rows and not audit_path.exists():
        audit_rows.sort(key=lambda r: (r['run_id'], r['instance_id']))
        random.Random(42).shuffle(audit_rows)
        write_csv(audit_path, audit_rows[:(len(audit_rows) + 9) // 10])
    audit = []
    if audit_path.exists():
        with audit_path.open(newline='') as stream:
            audit = list(csv.DictReader(stream))
    runs = [arm for _, arm in arms.values()]
    result = {'status': 'complete', 'primary_budget_usd': budgets[-1], 'pairs': comparisons, 'arms': runs,
              'primary_pairs_complete': len(primary_rows), 'planned_pairs': len(comparisons),
              'primary_delta_accuracy': (sum(p['primary']['delta_accuracy'] for p in comparisons
                                             if p['primary']['status'] == 'complete') / len(primary_rows)
                                         if primary_rows else None),
              'primary_uncertainty': cluster_interval(primary_rows),
              'stability_pairs': len(stability_deltas),
              'mean_stability_delta': {k: sum(d[k] for d in stability_deltas) / len(stability_deltas)
                                       for k in ('rounds', 'cost_usd')} if stability_deltas else None,
              'stability_rates': {name: sum(a['stability_status'] == 'established' for a in runs
                                           if a['run_id'].endswith(':' + name)) / len(comparisons)
                                  for name in experiment.cfg['arms']},
              'manual_semantic_audit': {'sample_size': len(audit),
                  'reviewed': sum(r['manual_decision'] in ('approve', 'reject', 'ambiguous') for r in audit),
                  'disagreements': sum(r['manual_decision'] in ('reject', 'ambiguous') for r in audit)}}
    save(root/'summary.json', result)
    save(root/'paired-tasks.json', per_task)
    write_csv(root/'paired-tasks.csv', per_task)
    chart(root/'holdout-by-budget.svg', series, 'GEPA holdout accuracy by optimization budget', 'budget_usd', 'accuracy')
    return result
