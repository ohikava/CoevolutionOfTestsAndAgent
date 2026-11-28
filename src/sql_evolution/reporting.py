"""Retrospective stability, clustered paired comparisons, CSVs and SVG curves."""
import csv
import html
from sql_evolution.artifacts import version_hash
import random
from sql_evolution.datasets import read, save
from sql_evolution.accounting import collect, totals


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
            'disagreements': sum(r['manual_decision'] in ('reject', 'ambiguous') for r in rows)}


def report(root):
    cfg=read(root/'config.json')
    splits=read(root/'split.json')
    ledger=collect(root)
    iterations,checkpoints,finals,pairs=[],[],[],[]
    train_series,holdout_series=[],[]
    audit_tasks={}
    for split in splits:
        for replicate in range(cfg['replicates']):
            final_records={}
            for arm in cfg['arms']:
                base=root/f"split-{split['seed']}"/f'replicate-{replicate}'/arm
                cps=[read(base/'checkpoints'/f'{i}.json') for i in range(cfg['max_iterations']+1)]
                points=[read(base/'holdout'/f'{i}.json') for i in cfg['checkpoint_iterations']]
                stable=stability(points,cfg['holdout_target_accuracy'],cfg['min_stable_checkpoints'])
                meta=dict(split_seed=split['seed'],replicate_id=replicate,arm=arm)
                ts,hs=[],[]
                prior_known_cost=0
                for cp in cps:
                    score=cp['score']
                    row=dict(**meta,iteration=cp['iteration'],update_status=cp['update_status'],
                        optimizer_status=cp.get('optimizer_status',cp['update_status']),
                        generation_status=cp.get('generation_status','not_recorded'),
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
                    row['cumulative_known_cost']=cp['training']['known_cost_usd']
                    row['unknown_executions']=cp['training']['unknown_executions']
                    row['trace_ids']=';'.join(r.get('trace_id') or '' for r in ledger if all(r.get(k)==v for k,v in meta.items()) and r.get('iteration')==cp['iteration'] and r.get('phase')!='checkpoint_holdout')
                    prior_known_cost=cp['training']['known_cost_usd']
                    iterations.append(row)
                    ts.append(row)
                for point in points:
                    row={**meta,'iteration':point['iteration'],'agent_hash':point['agent_hash'],
                        **point['score'],'cumulative_cost':point['training']['cost_usd'],
                        'training_tokens':point['training']['tokens'],'training_wall_seconds':point['training']['wall_seconds'],
                        'holdout_cost':point['holdout_cost']['cost_usd'],
                        'evaluation_ids':';'.join(r['evaluation_id'] for r in point['records']),
                        'trace_ids':';'.join(r.get('trace_id') or '' for r in point['records']),
                        'stable':point['iteration']==stable['stable_iteration']}
                    checkpoints.append(row)
                    hs.append(row)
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
                expenses=[r for r in ledger if all(r.get(k)==v for k,v in meta.items())]
                holdout_expenses=[r for r in expenses if r.get('phase')=='checkpoint_holdout']
                finals.append(dict(**meta,**stable,iterations=cfg['max_iterations'],optimizer_calls=final['optimizer_calls'],
                    applied=final['applied'],unchanged=final['unchanged'],stop_reason='fixed_horizon',
                    degraded_rounds=sum(bool(cp.get('phase_failures') or cp.get('generation_errors')) for cp in cps),
                    train_size=final['score']['total'],train_original_accuracy=final['score']['original']['accuracy'],
                    train_synthetic_accuracy=final['score']['synthetic']['accuracy'],train_current_accuracy=final['score']['accuracy'],
                    final_holdout_correct=points[-1]['score']['correct'],final_holdout_total=points[-1]['score']['total'],
                    final_holdout_accuracy=points[-1]['score']['accuracy'],training_cost=final['training']['cost_usd'],
                    holdout_cost=totals(holdout_expenses)['cost_usd'],total_cost=totals(expenses)['cost_usd'],
                    training_known_cost=final['training']['known_cost_usd'],holdout_known_cost=totals(holdout_expenses)['known_cost_usd'],
                    total_known_cost=totals(expenses)['known_cost_usd'],unknown_executions=totals(expenses)['unknown_executions'],
                    tokens=totals(expenses)['tokens'],wall_seconds=totals(expenses)['wall_seconds']))
                final_records[arm]=points[-1]['records']
            pairs.append(dict(split_seed=split['seed'],replicate_id=replicate,
                **paired(final_records['static'],final_records['dynamic'],{t['instance_id']:t['db'] for t in split['holdout']})))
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
    audit_path=root/'semantic-audit.csv'
    if not audit_path.exists() and audit_tasks:
        candidates=sorted(audit_tasks)
        random.Random(42).shuffle(candidates)
        count=max(1,(len(candidates)+9)//10)
        write_csv(audit_path,[audit_tasks[i] for i in candidates[:count]])
    manual_audit={**audit_counts(audit_path),
        'policy':'Deterministic 10% sample (at least one); manual decisions annotate the completed experiment and never alter frozen trajectories.'}
    value={'status':'complete','failure_policy':cfg.get('failure_policy','continue'),
        'has_partial_stages':any(f['degraded_rounds'] for f in finals),'finals':finals,'paired':pairs,'aggregate':aggregate,
        'conditional_both_established_pairs':conditional,
        'pooled_final_comparison':paired(pooled_static,pooled_dynamic,pooled_db),
        'uncertainty_note':'Database-cluster intervals retain common databases across overlapping splits and repeats. Few clusters give weak uncertainty estimates; fixed split seeds do not make model calls deterministic.',
        'manual_semantic_audit':manual_audit,
        'cost':totals(ledger),'semantic_validation_cost':totals([r for r in ledger if r.get('phase')=='semantic_validation']),
        'retry_cost':totals([r for r in ledger if r['attempt']>1]),'setup_cost':totals([r for r in ledger if not r.get('arm')])}
    for name,rows in [('iterations',iterations),('checkpoints',checkpoints),('finals',finals),('paired',pairs)]:
        write_csv(root/(name+'.csv'),rows)
    for x in ('iteration','cumulative_cost'):
        for y in ('current_accuracy','original_accuracy','synthetic_accuracy','train_size'):
            chart(root/f'train-{y}-{x}.svg',train_series,f'Train {y}',x,y)
        chart(root/f'holdout-{x}.svg',holdout_series,'Holdout accuracy (frozen trajectories)',x,'accuracy')
    save(root/'comparison.json',value)
    return value
