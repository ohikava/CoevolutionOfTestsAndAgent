"""Retrospective stability, clustered paired comparisons, CSVs and SVG curves."""
import csv
import html
from sql_evolution.artifacts import version_hash
import random
from sql_evolution.datasets import read, save
from sql_evolution.accounting import collect, elapsed_seconds, retry_costs, totals


def stability(points, target=.8, minimum=3):
    if not points or any(not p['score']['valid'] or p['score']['accuracy'] is None for p in points):
        return dict(stable_iteration=None,stability_status='incomplete',stability_reason='incomplete_evaluation',training_cost_to_stability=None)
    suffix = []
    for point in reversed(points):
        if point['score']['accuracy'] < target:
            break
        suffix.append(point)
    if len(suffix) >= minimum:
        first=suffix[-1]
        return dict(stable_iteration=first['iteration'],stability_status='established',stability_reason=None,
                    training_cost_to_stability=first['training']['cost_usd'])
    return dict(stable_iteration=None,stability_status='not_established_within_horizon',
        stability_reason='insufficient_subsequent_checkpoints' if suffix else 'target_not_maintained',training_cost_to_stability=None)


def paired(static, dynamic, db_by_id, seed=42):
    a={r['instance_id']:r for r in static}
    b={r['instance_id']:r for r in dynamic}
    if a.keys()!=b.keys() or any(r.get('score') not in (0,1) for r in static+dynamic):
        return {'status':'incomplete'}
    counts={'both_correct':0,'only_static':0,'only_dynamic':0,'both_incorrect':0}
    clusters={}
    for i in a:
        x,y=a[i]['score'],b[i]['score']
        label='both_correct' if x and y else 'only_static' if x else 'only_dynamic' if y else 'both_incorrect'
        counts[label]+=1
        clusters.setdefault(db_by_id[i],[]).append(y-x)
    rng=random.Random(seed)
    groups=list(clusters.values())
    draws=[]
    for _ in range(2000):
        values=[v for group in rng.choices(groups,k=len(groups)) for v in group]
        draws.append(sum(values)/len(values))
    draws.sort()
    return dict(status='complete',**counts,delta_accuracy=sum(b[i]['score']-a[i]['score'] for i in a)/len(a),
        confidence_interval_95=[draws[49],draws[1949]] if len(groups)>1 else None,
        uncertainty_method='paired database-cluster percentile bootstrap, 2000 resamples',database_clusters=len(groups))


def write_csv(path, rows):
    if not rows:
        return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def chart(path, series, title, x_key, y_key):
    colors=['#2563eb','#dc2626','#059669','#9333ea','#d97706','#0891b2']
    finite=[(p.get(x_key),p.get(y_key)) for _,points in series for p in points
            if p.get(x_key) is not None and p.get(y_key) is not None]
    xmax=max([x for x,y in finite] or [1]) or 1
    ymax=max([y for x,y in finite] or [1]) or 1
    if 'accuracy' in y_key:
        ymax=1
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="650" viewBox="0 0 1000 650"><rect width="1000" height="650" fill="white"/><text x="50" y="30" font-size="20">{html.escape(title)}</text><path d="M60 60V480H950" fill="none" stroke="black"/>']
    for n,(label,points) in enumerate(series):
        color=colors[n%len(colors)]
        segments=[]
        for p in points:
            x,y=p.get(x_key),p.get(y_key)
            if x is not None and y is not None:
                segments.append(f'{60+890*x/xmax:.2f},{480-400*y/ymax:.2f}')
        parts.append(f'<polyline points="{" ".join(segments)}" fill="none" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<text x="{60+(n%3)*305}" y="{535+(n//3)*20}" fill="{color}" font-size="12">{html.escape(label)}</text>')
        for p in points:
            if p.get('stable') and p.get(x_key) is not None and p.get(y_key) is not None:
                parts.append(f'<circle cx="{60+890*p[x_key]/xmax}" cy="{480-400*p[y_key]/ymax}" r="6" fill="{color}"/>')
    parts.append(f'<text x="60" y="505">0</text><text x="900" y="505">{xmax:.3g}</text><text x="15" y="80">{ymax:.3g}</text><text x="400" y="525">{html.escape(x_key)}</text></svg>')
    path.write_text(''.join(parts))


def audit_counts(path):
    rows = []
    if path.exists():
        with path.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
    return {'sample_size': len(rows),
            'reviewed': sum(r['manual_decision'] in ('approve', 'reject', 'ambiguous') for r in rows),
            'disagreements': sum(r['manual_decision'] in (
                ('approve', 'ambiguous') if r.get('automated_decision') == 'rejected' else ('reject', 'ambiguous')
            ) for r in rows)}


def sample_audit(path, candidates):
    # Existing samples may already contain a human's decisions.
    if candidates and not path.exists():
        keys = sorted(candidates)
        random.Random(42).shuffle(keys)
        write_csv(path, [candidates[i] for i in keys[:(len(keys)+9)//10]])
    return audit_counts(path)


def diagnostic_columns(score):
    diagnostics = score.get('diagnostics')
    if diagnostics is None:
        return {}
    positive = diagnostics['spider_official_positive_full_rows']
    fixture = diagnostics['fixture_original']
    return {
        'spider_positives_full_row_matches': positive.get('match', 0),
        'spider_positives_full_row_mismatches': positive.get('mismatch', 0),
        'spider_positives_full_row_unresolved': positive.get('inconclusive', 0) + positive.get('unavailable', 0),
        'fixture_original_mismatches': fixture.get('mismatch', 0),
        'fixture_original_checked': fixture.get('match', 0) + fixture.get('mismatch', 0),
    }


def _checkpoint_elapsed(cost, records):
    if 'elapsed_seconds' in cost:
        return cost['elapsed_seconds']
    # Older checkpoints can be reconstructed only when the ledger covers every recorded execution.
    records = list(records)
    if len(records) != cost.get('executions'):
        return None
    return elapsed_seconds(records)


def report(root):
    cfg=read(root/'config.json')
    splits=read(root/'split.json')
    ledger=collect(root)
    iterations,checkpoints,finals,pairs=[],[],[],[]
    train_series,holdout_series=[],[]
    audit_tasks={}
    rejected_tasks={}
    for split in splits:
        for replicate in range(cfg['replicates']):
            final_records={}
            baseline_accuracy={}
            for arm in cfg['arms']:
                base=root/f"split-{split['seed']}"/f'replicate-{replicate}'/arm
                cps=[read(base/'checkpoints'/f'{i}.json') for i in range(cfg['max_iterations']+1)]
                points=[read(base/'holdout'/f'{i}.json') for i in cfg['checkpoint_iterations']]
                stable=stability(points,cfg['holdout_target_accuracy'],cfg['min_stable_checkpoints'])
                meta=dict(split_seed=split['seed'],replicate_id=replicate,arm=arm)
                ts,hs=[],[]
                expenses=[r for r in ledger if all(r.get(k)==v for k,v in meta.items())]
                training_expenses=[r for r in expenses if r.get('phase')!='checkpoint_holdout']
                holdout_expenses=[r for r in expenses if r.get('phase')=='checkpoint_holdout']
                training_elapsed = {}
                prior_known_cost=0
                for cp in cps:
                    score=cp['score']
                    iteration = cp['iteration']
                    training_elapsed[iteration] = _checkpoint_elapsed(cp['training'], (
                        r for r in training_expenses if r.get('iteration') is not None and r['iteration'] <= iteration))
                    row=dict(**meta,iteration=cp['iteration'],update_status=cp['update_status'],
                        optimizer_status=cp.get('optimizer_status',cp['update_status']),
                        generation_status=('disabled_by_protocol' if arm == 'static' and cp['iteration'] else
                                           cp.get('generation_status','not_recorded')),
                        generation_timing=cp.get('generation_timing'),
                        generation_source_iteration=cp.get('generation_source_iteration'),
                        new_synthetic_failures=(len(cp['newly_failed_synthetic_ids'])
                            if 'newly_failed_synthetic_ids' in cp else None),
                        optimizer_input_synthetic_failures=(len(cp['optimizer_input_synthetic_failure_ids'])
                            if 'optimizer_input_synthetic_failure_ids' in cp else None),
                        optimizer_cited_synthetic_failures=(len(cp['optimizer_cited_synthetic_failure_ids'])
                            if 'optimizer_cited_synthetic_failure_ids' in cp else None),
                        applied_with_synthetic_evidence=cp.get('applied_with_synthetic_evidence'),
                        candidate_repairs=cp.get('candidate_repairs',0),repaired_admitted=cp.get('repaired_admitted',0),
                        phase_failure_count=len(cp.get('phase_failures',[]))+len(cp.get('generation_errors',[])),
                        agent_hash=version_hash(cp['version']),
                        dataset_hash=cp['dataset']['sha256'],train_size=score['total'],
                        correct=score['correct'],current_accuracy=score['accuracy'],
                        original_accuracy=score['original']['accuracy'],synthetic_accuracy=score['synthetic']['accuracy'],
                        original_total=score['original']['total'],synthetic_total=score['synthetic']['total'],
                        original_correct=score['original']['correct'],synthetic_correct=score['synthetic']['correct'],
                        original_metric='spider2-lite-column-v1',
                        synthetic_metric=','.join(score['synthetic'].get('metrics', [])) or 'synthetic-whole-row-multiset-v1',
                        delta_accuracy=cp.get('delta_accuracy'),fixed=len(cp.get('comparison',{}).get('fixed',[])),
                        regressed=len(cp.get('comparison',{}).get('regressed',[])),generated=cp.get('generated',0),
                        admitted=cp.get('admitted',0),rejected=cp.get('rejected',0),
                        cumulative_cost=cp['training']['cost_usd'],tokens=cp['training']['tokens'],
                        wall_seconds=cp['training']['wall_seconds'],stop_reason='fixed_horizon' if cp['iteration']==cfg['max_iterations'] else cp.get('reason'))
                    row['stage_known_cost']=cp['training']['known_cost_usd']-prior_known_cost
                    row.update(diagnostic_columns(score))
                    row['cumulative_known_cost']=cp['training']['known_cost_usd']
                    row['unknown_executions']=cp['training']['unknown_executions']
                    row['worker_seconds']=cp['training']['wall_seconds']
                    row['elapsed_seconds']=training_elapsed[iteration]
                    row['trace_ids']=';'.join(r.get('trace_id') or '' for r in ledger if all(r.get(k)==v for k,v in meta.items()) and r.get('iteration')==cp['iteration'] and r.get('phase')!='checkpoint_holdout')
                    prior_known_cost=cp['training']['known_cost_usd']
                    iterations.append(row)
                    ts.append(row)
                    if cp.get('rejected'):
                        admission_path = base/f"iteration-{cp['iteration']}"/'generation'/'admission.json'
                        for index, rejected in enumerate(read(admission_path)['rejected']):
                            key = (split['seed'], replicate, arm, cp['iteration'], index)
                            candidate = rejected.get('candidate_path')
                            rejected_tasks[key] = dict(**meta, iteration=cp['iteration'], question=rejected.get('question'),
                                reason=rejected.get('reason'), candidate_sha256=rejected.get('candidate_sha256'),
                                candidate_path=str(admission_path.parent.relative_to(root)/candidate) if candidate else None,
                                admission_path=str(admission_path.relative_to(root)), rejection_index=index,
                                automated_decision='rejected', manual_decision='', notes='')
                previous_version = None
                for point in points:
                    row={**meta,'iteration':point['iteration'],'agent_hash':point['agent_hash'],
                        'same_version_as_previous_holdout':point['agent_hash'] == previous_version,
                        **diagnostic_columns(point['score']),
                        **point['score'],'cumulative_cost':point['training']['cost_usd'],
                        'training_tokens':point['training']['tokens'],'training_wall_seconds':point['training']['wall_seconds'],
                        'training_worker_seconds':point['training']['wall_seconds'],
                        'training_elapsed_seconds':training_elapsed[point['iteration']],
                        'holdout_cost':point['holdout_cost']['cost_usd'],
                        'holdout_elapsed_seconds':_checkpoint_elapsed(point['holdout_cost'], (
                            r for r in holdout_expenses if r.get('iteration') == point['iteration'])),
                        'evaluation_ids':';'.join(r['evaluation_id'] for r in point['records']),
                        'trace_ids':';'.join(r.get('trace_id') or '' for r in point['records']),
                        'stable':point['iteration']==stable['stable_iteration']}
                    checkpoints.append(row)
                    hs.append(row)
                    previous_version = point['agent_hash']
                label=f"{split['seed']}/{replicate}/{arm}"
                train_series.append((label,ts))
                holdout_series.append((label,hs))
                final=cps[-1]
                for task in final['dataset']['tasks']:
                    i=task['instance_id']
                    if i in final['dataset']['references']:
                        audit_tasks[i]={'instance_id':i,'question':task['question'],'db':task['db'],
                            'reference_sql':final['dataset']['references'][i]['reference_sql'],
                            'automated_decision':'admitted','manual_decision':'','notes':''}
                arm_cost = totals(expenses)
                holdout_cost = totals(holdout_expenses)
                finals.append(dict(**meta,**stable,iterations=cfg['max_iterations'],optimizer_calls=final['optimizer_calls'],
                    optimizer_rounds=sum(bool(cp.get('optimizer_status') and cp['optimizer_status'] != 'skipped_no_failures')
                                         for cp in cps[1:]) if all('optimizer_status' in cp for cp in cps[1:]) else None,
                    applied_rounds_with_synthetic_evidence=sum(cp['applied_with_synthetic_evidence'] for cp in cps[1:])
                        if all('applied_with_synthetic_evidence' in cp for cp in cps[1:]) else None,
                    distinct_holdout_versions=len({point['agent_hash'] for point in points}),
                    final_holdout_diagnostics=points[-1]['score'].get('diagnostics'),
                    applied=final['applied'],unchanged=final['unchanged'],stop_reason='fixed_horizon',
                    degraded_rounds=sum(bool(cp.get('phase_failures') or cp.get('generation_errors')) for cp in cps),
                    train_size=final['score']['total'],train_original_accuracy=final['score']['original']['accuracy'],
                    train_synthetic_accuracy=final['score']['synthetic']['accuracy'],train_current_accuracy=final['score']['accuracy'],
                    final_holdout_correct=points[-1]['score']['correct'],final_holdout_total=points[-1]['score']['total'],
                    final_holdout_accuracy=points[-1]['score']['accuracy'],training_cost=final['training']['cost_usd'],
                    holdout_cost=holdout_cost['cost_usd'],total_cost=arm_cost['cost_usd'],
                    training_known_cost=final['training']['known_cost_usd'],holdout_known_cost=holdout_cost['known_cost_usd'],
                    total_known_cost=arm_cost['known_cost_usd'],unknown_executions=arm_cost['unknown_executions'],
                    tokens=arm_cost['tokens'],wall_seconds=arm_cost['wall_seconds'],
                    worker_seconds=arm_cost['worker_seconds'],elapsed_seconds=arm_cost['elapsed_seconds'],
                    training_elapsed_seconds=training_elapsed[final['iteration']],
                    holdout_elapsed_seconds=holdout_cost['elapsed_seconds']))
                final_records[arm]=points[-1]['records']
                baseline_accuracy[arm]=points[0]['score']['accuracy']
            db_by_id={t['instance_id']:t['db'] for t in split['holdout']}
            baseline_delta = (baseline_accuracy['dynamic'] - baseline_accuracy['static']
                              if all(v is not None for v in baseline_accuracy.values()) else None)
            pairs.append(dict(split_seed=split['seed'],replicate_id=replicate,
                baseline_delta_accuracy=baseline_delta,
                **paired(final_records['static'],final_records['dynamic'],db_by_id)))
    # Overlapping splits remain one DB cluster in pooled uncertainty.
    pooled_static,pooled_dynamic,pooled_db=[],[],{}
    for split in splits:
        for replicate in range(cfg['replicates']):
            by_id={t['instance_id']:t['db'] for t in split['holdout']}
            for arm,out in [('static',pooled_static),('dynamic',pooled_dynamic)]:
                value=read(root/f"split-{split['seed']}"/f'replicate-{replicate}'/arm/'holdout'/f"{cfg['max_iterations']}.json")
                for record in value['records']:
                    original=record['instance_id']
                    key=f"{split['seed']}:{replicate}:{original}"
                    pooled_db[key]=by_id[original]
                    out.append({**record,'instance_id':key})
    aggregate={arm:{'runs':len([f for f in finals if f['arm']==arm]),
        'established_fraction':sum(f['stability_status']=='established' for f in finals if f['arm']==arm)/sum(f['arm']==arm for f in finals)} for arm in cfg['arms']}
    conditional=[]
    for split in splits:
        for replicate in range(cfg['replicates']):
            a,b=[next(f for f in finals if f['split_seed']==split['seed'] and f['replicate_id']==replicate and f['arm']==arm) for arm in cfg['arms']]
            if a['stable_iteration'] is not None and b['stable_iteration'] is not None:
                conditional.append(dict(split_seed=split['seed'],replicate_id=replicate,
                    dynamic_minus_static_iterations=b['stable_iteration']-a['stable_iteration'],
                    dynamic_minus_static_cost=(b['training_cost_to_stability']-a['training_cost_to_stability'])
                    if a['training_cost_to_stability'] is not None and b['training_cost_to_stability'] is not None else None))
    manual_audit={**sample_audit(root/'semantic-audit.csv', audit_tasks),
        'policy':'Deterministic 10% sample (at least one); manual decisions annotate the completed experiment and never alter frozen trajectories.'}
    value={'status':'complete','failure_policy':cfg.get('failure_policy','continue'),
        'has_partial_stages':any(f['degraded_rounds'] for f in finals),'finals':finals,'paired':pairs,'aggregate':aggregate,
        'conditional_both_established_pairs':conditional,
        'pooled_final_comparison':paired(pooled_static,pooled_dynamic,pooled_db),
        'uncertainty_note':'Database-cluster intervals retain common databases across overlapping splits and repeats. Few clusters give weak uncertainty estimates; fixed split seeds do not make model calls deterministic.',
        'manual_semantic_audit':manual_audit,
        'manual_rejection_audit':sample_audit(root/'semantic-rejection-audit.csv', rejected_tasks),
        'cost':totals(ledger),'semantic_validation_cost':totals([r for r in ledger if r.get('phase')=='semantic_validation']),
        **retry_costs(ledger), 'setup_cost':totals([r for r in ledger if not r.get('arm')]),
        'retry_cost_note': 'Repeated executions take precedence over repeated reviewer or generation stages in '
            'retry_cost_by_kind. Each retry contributes once to retry_cost. generation_repair_cost includes every '
            'generator revision, including its repeated executions. semantic_validation_cost includes review retries.',
        'timing_note': 'elapsed_seconds spans the first execution start through the last finish, including gaps. '
            'It is null when an execution lacks timing. worker_seconds and legacy wall_seconds sum recorded durations.'}
    for name,rows in [('iterations',iterations),('checkpoints',checkpoints),('finals',finals),('paired',pairs)]:
        write_csv(root/(name+'.csv'),rows)
    for x in ('iteration','cumulative_cost'):
        for y in ('current_accuracy','original_accuracy','synthetic_accuracy','train_size'):
            chart(root/f'train-{y}-{x}.svg',train_series,f'Train {y}',x,y)
        chart(root/f'holdout-{x}.svg',holdout_series,'Holdout accuracy (frozen trajectories)',x,'accuracy')
    save(root/'comparison.json',value)
    return value
