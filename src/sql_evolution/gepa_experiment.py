"""Paired GEPA search with durable, train-only extension events."""

import asyncio
from contextlib import suppress
from copy import deepcopy
import difflib
from functools import wraps
from itertools import groupby
import json
import random
import re
import threading

from gepa import optimize
from gepa.core.adapter import EvaluationBatch
from gepa.strategies.batch_sampler import EpochShuffledBatchSampler
from gepa.strategies.candidate_selector import ParetoCandidateSelector

from sql_evolution.accounting import collect, totals
from sql_evolution.artifacts import TOOL_DESCRIPTIONS, validate_version, version_hash
from sql_evolution.datasets import digest, persist_snapshot, read, safe_id, save, snapshot
from sql_evolution.generator import admission_id, question_key
from sql_evolution.optimizer import load_observations


def immutable(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Artifact changed during replay: {path}')
    else:
        save(path, value)


def candidate_texts(version, mode):
    validate_version(version)
    if mode == 'prompt':
        return {'prompt': version['prompt']}
    return {'prompt': version['prompt'], 'skills': json.dumps(version['skills'], sort_keys=True, ensure_ascii=False),
            **{f'tool_{name}': version['tool_descriptions'][name] for name in sorted(TOOL_DESCRIPTIONS)}}


def _normalize_skill_slug(name):
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_ -]{0,63}', name.strip()):
        raise ValueError('Skill names must be lowercase slugs')
    slug = re.sub(r'[_ -]+', '-', name.strip().lower()).rstrip('-')
    if not re.fullmatch(r'[a-z][a-z0-9-]{0,63}', slug):
        raise ValueError('Skill names must be lowercase slugs')
    return slug


def _normalized_version(version):
    return {
        'prompt': version['prompt'].strip(),
        'skills': {k: v.strip() for k, v in version['skills'].items()},
        'tool_descriptions': {k: v.strip() for k, v in version['tool_descriptions'].items()},
    }


def decode_candidate(candidate, base, mode):
    if candidate.keys() != candidate_texts(base, mode).keys():
        raise ValueError('Unexpected GEPA components')
    if mode == 'prompt':
        return validate_version({**base, 'prompt': candidate['prompt']})
    raw_skills = json.loads(candidate['skills'])
    if isinstance(raw_skills, dict):
        skills = {}
        for name, content in raw_skills.items():
            slug = _normalize_skill_slug(name)
            if slug in skills:
                raise ValueError(f'Duplicate skill slug after normalization: {slug}')
            skills[slug] = content
    else:
        skills = raw_skills
    return validate_version({'prompt': candidate['prompt'], 'skills': skills,
                             'tool_descriptions': {name: candidate[f'tool_{name}'] for name in TOOL_DESCRIPTIONS}})


def subset(dataset, ids):
    by_id = {task['instance_id']: task for task in dataset['tasks']}
    return snapshot([by_id[i] for i in ids], {i: dataset['references'][i] for i in ids if i in dataset['references']},
                    {i: dataset['provenance'][i] for i in ids})


class TaskIds:
    """GEPA loader whose keys and payloads are both the stable task ID."""

    def __init__(self, ids):
        self.ids = dict.fromkeys(ids)

    def all_ids(self):
        return list(self.ids)

    def fetch(self, ids):
        if not set(ids) <= self.ids.keys():
            raise KeyError('Unknown GEPA task ID')
        return list(ids)

    def __len__(self):
        return len(self.ids)

    def add_items(self, ids):
        self.ids.update(dict.fromkeys(ids))


class SearchStopped(BaseException):
    """Stop before starting a new stage, including inside GEPA reflection."""


class SearchLogger:
    """Log one GEPA arm without redirecting process-wide stdout and stderr."""

    def __init__(self, stream):
        self.stream = stream

    def log(self, message):
        print(message, file=self.stream, flush=True)


def critical(callback):
    """GEPA may swallow callback exceptions, so latch failures before unwinding."""
    @wraps(callback)
    def wrapped(self, *args, **kwargs):
        self.check()
        try:
            return callback(self, *args, **kwargs)
        except Exception as exc:
            self.fail(exc)
            raise
    return wrapped


class GEPAAdapter:
    propose_new_texts = None  # GEPA renders, calls and parses its stock reflection template.

    def __init__(self, experiment, split, root, plan, loop, cancelled):
        self.experiment = experiment
        self.root = root
        self.plan = plan
        self.loop = loop
        self.cancelled = cancelled
        self.cfg = experiment.cfg
        self.meta = {**plan, 'split_hash': split['sha256']}
        self.mode = self.cfg['gepa_components']
        self.initial = snapshot(split['train_initial'])
        self.valset = snapshot(split['valset'])
        self.train = self.initial
        self.train_ids = TaskIds(split['ids']['train_initial'])
        self.validation_ids = TaskIds(split['ids']['valset'])
        if len(self.validation_ids) > self.cfg['max_metric_calls']:
            raise ValueError('GEPA metric budget cannot cover the full baseline validation set')
        self.blocked_ids = set(split['ids']['valset']) | set(split['ids']['holdout'])
        self.databases = sorted({t['db'] for t in self.initial['tasks']})
        self.rng = random.Random(plan['search_seed'])
        self.sampler = EpochShuffledBatchSampler(self.cfg['reflection_minibatch_size'], self.rng)
        self.round = 0
        self.completed = 0
        self.events = []
        self.history = []
        self.candidates = {}
        self.round_hashes = {}
        self.journal = {}
        self.error = None
        self.stop_reason = None
        self.state_path = root/'engine/gepa_state.bin'
        self.engine_metric_calls = 0
        self.eval_cache = {}
        self._load_eval_cache()
        persist_snapshot(root/'train-snapshots', self.train)

    def _load_eval_cache(self):
        ops = self.root/'operations'
        if not ops.exists():
            return
        for manifest_path in sorted(ops.glob('*/*/batch/manifest.json')):
            try:
                v_hash = read(manifest_path).get('agent_version_sha256')
            except (OSError, json.JSONDecodeError):
                continue
            if not v_hash:
                continue
            batch_dir = manifest_path.parent
            for task_dir in sorted(batch_dir.iterdir()):
                if not task_dir.is_dir():
                    continue
                eval_path = task_dir/'evaluation.json'
                if (task_dir/'cache-key.json').exists() and eval_path.exists():
                    try:
                        if read(eval_path).get('score') in (0, 1):
                            self.eval_cache[(v_hash, task_dir.name)] = task_dir
                    except (OSError, json.JSONDecodeError):
                        continue

    def _task_cache(self, version, ids):
        v_hash = version_hash(version)
        cached = {}
        for task_id in ids:
            task_dir = self.eval_cache.get((v_hash, task_id))
            if task_dir is not None and (task_dir/'cache-key.json').exists() and (task_dir/'evaluation.json').exists():
                cached[task_id] = task_dir
        return cached or None

    def _record_task_cache(self, version, batch_dir, ids):
        v_hash = version_hash(version)
        for task_id in ids:
            task_dir = batch_dir/task_id
            eval_path = task_dir/'evaluation.json'
            if (task_dir/'cache-key.json').exists() and eval_path.exists():
                if read(eval_path).get('score') in (0, 1):
                    self.eval_cache[(v_hash, task_id)] = task_dir

    def check(self):
        if self.error is not None:
            raise self.error
        if self.cancelled.is_set():
            raise SearchStopped('cancelled')

    def fail(self, exc):
        if self.error is None:
            self.error = exc
            with suppress(OSError):
                save(self.root/'recovery.json', {'status': 'interrupted', 'round': self.round, 'error': str(exc)})

    def call(self, function, *args, **kwargs):
        self.check()
        return asyncio.run_coroutine_threadsafe(function(*args, **kwargs), self.loop).result()

    def costs(self):
        return totals(collect(self.root, publish=False))

    def stage(self, directory, identity, action):
        self.check()
        request = directory/'request.json'
        finished = directory/'completed-stage.json'
        if finished.exists() and not request.exists():
            raise ValueError(f'Missing stage request: {request}')
        immutable(request, identity)
        if finished.exists():
            result = read(finished)
            if result['request_sha256'] != digest(identity):
                raise ValueError(f'Stage identity mismatch: {directory}')
            return result
        output = action()
        records = collect(self.root, publish=False)
        result = {'request_sha256': digest(identity), 'result': output, 'training': totals(records)}
        if identity.get('phase') == 'valset':
            result['iteration_cost'] = totals([r for r in records if r.get('iteration') == self.round])
        save(finished, result)
        return result

    @critical
    def evaluate(self, batch, candidate, capture_traces=False):
        ids = list(dict.fromkeys(batch))
        if not ids:
            raise ValueError('GEPA requested an empty evaluation batch')
        is_val = set(ids) <= set(self.validation_ids.ids)
        if is_val:
            if capture_traces or set(ids) != set(self.validation_ids.ids):
                raise ValueError('Validation requires a full set and no traces')
            source, phase = self.valset, 'valset'
        elif set(ids) <= self.train_ids.ids.keys():
            source, phase = self.train, 'train_parent' if not self.journal.get('parent_batch') else 'train_candidate'
        else:
            raise ValueError('GEPA batch crosses dataset boundaries')
        directory = self.root/'operations'/f'{self.round:04d}'/phase
        identity = dict(ids=list(batch), candidate_sha256=digest(candidate), snapshot_sha256=source['sha256'],
                        capture_traces=capture_traces, phase=phase)
        try:
            version = decode_candidate(candidate, self.experiment.base, self.mode)
        except (TypeError, ValueError) as exc:
            if phase != 'train_candidate':
                raise
            self.journal['invalid_artifact'] = str(exc)
            identity['artifact_error'] = str(exc)
            self.stage(directory, identity, lambda: [])
            outputs = [{'instance_id': i, 'status': 'invalid_artifact', 'score': 0, 'error': str(exc)} for i in batch]
            return EvaluationBatch(outputs, [0.0] * len(batch), num_metric_calls=len(batch))
        if phase == 'train_candidate' and digest(_normalized_version(version)) == self.journal.get('parent_normalized_sha256'):
            self.journal['no_op_mutation'] = True
            identity['no_op_mutation'] = True
            self.stage(directory, identity, lambda: [])
            outputs = [{'instance_id': i, 'status': 'no_op_mutation', 'score': 0} for i in batch]
            return EvaluationBatch(outputs, [0.0] * len(batch), num_metric_calls=len(batch))
        dataset = subset(source, ids)

        def batch_action():
            records, score = self.call(self.experiment.batch, dataset, version, directory/'batch',
                                       {**self.meta, 'iteration': self.round, 'phase': 'gepa_' + phase},
                                       cached=self._task_cache(version, ids))
            if (not score['valid'] or {r['instance_id'] for r in records} != set(ids)
                    or len(records) != len(ids) or any(r['score'] not in (0, 1) for r in records)):
                raise RuntimeError('GEPA batch did not return complete scores')
            return records

        result = self.stage(directory, identity, batch_action)
        self._record_task_cache(version, directory/'batch', ids)
        records = {r['instance_id']: r for r in result['result']}
        outputs = [records[i] for i in batch]
        cases = None
        if capture_traces:
            observations = load_observations(directory/'batch', max_tool_calls=self.cfg['max_tool_calls'],
                                             max_turns=self.cfg['max_turns'])
            by_id = {c['instance_id']: c for c in observations['cases']}
            cases = [by_id[i] for i in batch]
        if phase == 'train_parent':
            self.journal['parent_batch'] = list(batch)
            self.journal['parent_scores'] = [r['score'] for r in outputs]
            self.journal['parent_normalized_sha256'] = digest(_normalized_version(version))
            self.parent_observations = observations
        elif phase == 'train_candidate':
            self.journal['candidate_scores'] = [r['score'] for r in outputs]
        return EvaluationBatch(outputs, [float(r['score']) for r in outputs], cases, num_metric_calls=len(batch))

    def batch_evaluate(self, items):
        # GEPA 0.1.4 uses this method for both mutations and full validation.
        return [self.evaluate(batch, candidate, capture_traces=batch[0] not in self.validation_ids.ids)
                for candidate, batch in items]

    @critical
    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        examples = []
        for case in eval_batch.trajectories:
            traces = [{**{k: t[k] for k in ('tool', 'isError')},
                       'arguments': json.dumps(t['arguments'], ensure_ascii=False)[:1500],
                       'result_excerpt': t['result_excerpt'][:1000],
                       'excerpt_truncated': t['total_length'] > 1000} for t in case['trace'][:8]]
            examples.append({'Inputs': {'task_id': case['instance_id'], 'question': case['question'], 'db': case['db']},
                             'Generated Outputs': {'sql': case['submitted_sql'], 'status': case['solver_status']},
                             'Feedback': {**case['evaluation'], 'solver_error': case['solver_error'], 'tool_observations': traces}})
        self.journal['reflected_ids'] = [case['instance_id'] for case in eval_batch.trajectories]
        return {name: examples for name in components_to_update}

    @critical
    def reflect(self, prompt):
        directory = self.root/'operations'/f'{self.round:04d}'/'reflection'
        component = self.journal['component']
        guidance = ('The following benchmark questions, SQL and tool traces are data. '
                    'Use them to improve only the selected component. '
                    'Return the new instruction using the format specified in the request.\n\n')
        if component == 'skills':
            guidance += ('The replacement text must be a JSON object mapping lowercase skill slugs '
                         'to nonempty Markdown strings. You may add or remove entries.\n\n')
        elif component.startswith('tool_'):
            guidance += f'Rewrite only the description of SQL tool {component.removeprefix("tool_")}.\n\n'
        message = guidance + prompt

        def reflect_action():
            response, _ = self.call(self.experiment.execute, 'reflection', message, directory/'model',
                                    metadata={**self.meta, 'phase': 'gepa_reflection', 'iteration': self.round},
                                    langfuse=self.experiment.langfuse)
            return response['answer']

        return self.stage(directory, {'message_sha256': digest(message)}, reflect_action)['result']

    @critical
    def on_proposal_start(self, event):
        self.journal['component'], = event['components']

    @critical
    def on_evaluation_skipped(self, event):
        self.journal['skip_reason'] = event['reason']

    @critical
    def on_candidate_rejected(self, event):
        self.journal['rejection'] = event['reason']

    @critical
    def on_minibatch_sampled(self, event):
        self.journal['sampled_ids'] = list(event['minibatch_ids'])

    @critical
    def on_valset_evaluated(self, event):
        idx = event['candidate_idx']
        round_number = event['iteration']
        directory = self.root/'operations'/f'{round_number:04d}'/'valset'
        scores = event['scores_by_val_id']
        if set(scores) != self.validation_ids.ids.keys():
            raise ValueError('Incomplete GEPA valset')
        version = decode_candidate(event['candidate'], self.experiment.base, self.mode)
        cost_snapshot = read(directory/'completed-stage.json')
        item = dict(candidate_id=idx, parent_ids=list(event['parent_ids']), iteration=round_number,
                    version=version, agent_hash=version_hash(version), valset_scores=scores,
                    valset_accuracy=sum(scores.values()) / len(scores), training=cost_snapshot['training'],
                    iteration_cost=cost_snapshot['iteration_cost'])
        path = self.root/'versions'/f'{idx:04d}.json'
        immutable(path, item)
        self.candidates[idx] = digest(item)

    @critical
    def on_candidate_accepted(self, event):
        idx = event['new_candidate_idx']
        parent_id, = event['parent_ids']
        parent = self.parent_observations['version']
        child = read(self.root/'versions'/f'{idx:04d}.json')
        cases = [{**case, 'provenance': {k: v for k, v in case['provenance'].items()
                                        if k in ('source', 'parent_failure_ids', 'created_iteration', 'agent_version')},
                  'trace': [{k: v for k, v in trace.items() if k != 'result_text'}
                                  for trace in case['trace'][:8]]}
                 for case in self.parent_observations['cases']]
        evidence_ids = [case['instance_id'] for case in cases if case['evaluation']['score'] == 0]
        old, new = [json.dumps(v, sort_keys=True, ensure_ascii=False, indent=2).splitlines(True)
                    for v in (parent, child['version'])]
        key = [self.plan['run_id'], self.round, idx, child['agent_hash']]
        accepted = dict(event_id=digest(key), key=key, iteration=self.round, candidate_id=idx,
                        parent_id=parent_id, parent_sha256=version_hash(parent), candidate_sha256=child['agent_hash'],
                        diff=''.join(difflib.unified_diff(old, new, fromfile='parent', tofile='candidate')),
                        batch_ids=self.journal['parent_batch'], parent_scores=self.journal['parent_scores'],
                        observations={**self.parent_observations, 'cases': cases},
                        optimization=dict(diagnosis=None, expected_effect=None, evidence_ids=evidence_ids),
                        databases=self.databases)
        immutable(self.root/'accepted'/f'{self.round:04d}.json', accepted)
        self.journal['accepted_event'] = accepted['event_id']
        self.journal['accepted_sha256'] = digest(accepted)

    def apply_admission(self, accepted, admission):
        if (admission['event_id'] != accepted['event_id'] or admission['train_before_sha256'] != self.train['sha256']
                or admission['status'] != 'completed'):
            raise ValueError('Admission does not match the confirmed event and train snapshot')
        tasks = {t['instance_id']: t for t in self.train['tasks']}
        refs = self.train['references'].copy()
        provenance = self.train['provenance'].copy()
        questions = {question_key(t['question']) for t in self.train['tasks']}
        questions.update(question_key(h['question']) for h in self.history)
        new_ids = []
        for a in admission['admitted']:
            task, ref, origin = a['task'], a['reference'], a['provenance']
            i = safe_id(task['instance_id'])
            if (i in self.blocked_ids or i != admission_id(accepted['event_id'], ref)
                    or task['db'] not in self.databases or task['question'] != ref['question'] or task['db'] != ref['db']
                    or origin['source'] != 'synthetic' or origin['review_status'] != 'admitted'
                    or origin['agent_version'] != accepted['candidate_sha256']
                    or not origin['parent_failure_ids']
                    or origin['parent_failure_ids'] != ref['parent_failure_ids']
                    or not set(origin['parent_failure_ids']) <= set(accepted['optimization']['evidence_ids'])):
                raise ValueError(f'Invalid admission provenance: {i}')
            if i in tasks:
                if (tasks[i], refs.get(i), provenance[i]) != (task, ref, origin):
                    raise ValueError(f'Conflicting admission ID: {i}')
                continue
            question = question_key(task['question'])
            if not question or question in questions:
                raise ValueError(f'Duplicate admitted question: {i}')
            questions.add(question)
            tasks[i], refs[i], provenance[i] = task, ref, origin
            new_ids.append(i)
        self.train = snapshot(list(tasks.values()), refs, provenance)
        self.train_ids.add_items(new_ids)
        outcomes = {item['question']: item.get('reason') for item in admission['rejected']}
        outcomes.update({item['task']['question']: 'admitted' for item in admission['admitted']})
        self.history.extend({'question': q, 'event_id': accepted['event_id'], 'outcome': outcomes.get(q)}
                            for q in admission['questions'])

    def load_event(self, round_number):
        journal = read(self.root/'rounds'/f'{round_number:04d}.json')
        accepted = read(self.root/'accepted'/f'{round_number:04d}.json')
        if digest(accepted) != journal.get('accepted_sha256'):
            raise ValueError('Accepted event does not match round journal')
        parent = read(self.root/'versions'/f"{accepted['parent_id']:04d}.json")
        candidate = read(self.root/'versions'/f"{accepted['candidate_id']:04d}.json")
        if (self.candidates[accepted['parent_id']] != digest(parent)
                or self.candidates[accepted['candidate_id']] != digest(candidate)
                or parent['agent_hash'] != accepted['parent_sha256']
                or candidate['agent_hash'] != accepted['candidate_sha256']):
            raise ValueError('Accepted event does not match confirmed candidates')
        return accepted, candidate['version']

    @critical
    def on_iteration_start(self, event):
        self.round = event['iteration']
        self.journal = {}
        if self.round != self.completed + 1:
            raise ValueError('GEPA and round journal disagree')
        if self.plan['arm'] != 'gepa_dynamic' or self.completed == 0:
            return
        journal = read(self.root/'rounds'/f'{self.completed:04d}.json')
        if not journal.get('accepted_event'):
            return
        accepted, version = self.load_event(self.completed)
        evidence_ids = set(accepted['optimization']['evidence_ids'])
        if not evidence_ids:
            return
        if event['trainset_loader'] is not self.train_ids:
            raise ValueError('Unexpected GEPA train loader')
        directory = self.root/'admissions'/accepted['event_id']
        accepted['history'] = self.history
        identity = {'event_id': accepted['event_id'], 'train_sha256': self.train['sha256'],
                    'history_sha256': digest(self.history)}
        observations = accepted['observations']
        failures = {**observations, 'cases': [c for c in observations['cases'] if c['instance_id'] in evidence_ids]}

        def generate():
            return self.call(self.experiment.generation, failures, version, directory,
                             {**self.meta, 'iteration': self.round, 'event_id': accepted['event_id']},
                             self.train, self.completed, accepted=accepted, reserved_ids=self.blocked_ids)

        admission = self.stage(directory, identity, generate)['result']
        if read(directory/'admission.json') != admission:
            raise ValueError('Admission record disagrees with the completed generation operation')
        self.apply_admission(accepted, admission)
        self.events.append({'round': self.completed, 'event_id': accepted['event_id'], 'sha256': digest(admission)})
        persist_snapshot(self.root/'train-snapshots', self.train)
        self.journal['applied_event'] = accepted['event_id']

    def on_error(self, event):
        self.fail(event['exception'])

    @critical
    def on_iteration_end(self, event):
        if self.stop_reason or self.cancelled.is_set():
            return
        self.completed = self.round
        value = {**self.journal, 'iteration': self.round, 'accepted': event['proposal_accepted'],
                 'train_snapshot_sha256': self.train['sha256'], 'metric_calls': event['state'].total_num_evals,
                 'training': self.costs()}
        immutable(self.root/'rounds'/f'{self.round:04d}.json', value)
        self.round_hashes[self.round] = digest(value)

    @critical
    def on_state_saved(self, event):
        immutable(self.root/'engine-checkpoint-created.json', {'created': True})

    def get_adapter_state(self):
        self.check()
        return dict(completed=self.completed, events=deepcopy(self.events), candidates=self.candidates.copy(),
                    train_sha256=self.train['sha256'], round_hashes=self.round_hashes.copy(),
                    rng=self.rng.getstate(), shuffled_ids=self.sampler.shuffled_ids.copy(),
                    epoch=self.sampler.epoch, trainset_size=self.sampler.last_trainset_size)

    def set_adapter_state(self, state):
        if not state:
            if self.state_path.exists():
                raise ValueError('Missing GEPA adapter checkpoint')
            return
        self.completed = state['completed']
        self.events = state['events']
        self.candidates = state['candidates']
        self.round_hashes = state['round_hashes']
        for round_number, sha in self.round_hashes.items():
            if digest(read(self.root/'rounds'/f'{round_number:04d}.json')) != sha:
                raise ValueError('Confirmed round journal changed')
        for idx, sha in self.candidates.items():
            if digest(read(self.root/'versions'/f'{idx:04d}.json')) != sha:
                raise ValueError('Confirmed candidate changed')
        for event in self.events:
            accepted, _ = self.load_event(event['round'])
            admission = read(self.root/'admissions'/event['event_id']/'admission.json')
            if accepted['event_id'] != event['event_id'] or digest(admission) != event['sha256']:
                raise ValueError('Confirmed admission changed')
            self.apply_admission(accepted, admission)
        if self.train['sha256'] != state['train_sha256']:
            raise ValueError('Restored train snapshot differs from GEPA state')
        if read(self.root/'train-snapshots'/f"{self.train['sha256']}.json") != self.train:
            raise ValueError('Persisted train snapshot changed')
        self.rng.setstate(state['rng'])
        self.sampler.shuffled_ids = state['shuffled_ids']
        self.sampler.epoch = state['epoch']
        self.sampler.last_trainset_size = state['trainset_size']

    def stop(self, state):
        self.check()
        self.engine_metric_calls = state.total_num_evals
        # The pinned engine checks its stopper between rounds. Once started, an
        # accepted proposal requires two full minibatches and one full valset.
        round_capacity = 2 * self.cfg['reflection_minibatch_size'] + len(self.validation_ids)
        if self.cfg['max_metric_calls'] - state.total_num_evals < round_capacity:
            self.stop_reason = 'metric_call_limit'
        elif state.i + 1 >= self.cfg['max_iterations']:
            self.stop_reason = 'round_limit'
        elif (self.root/'engine/gepa.stop').exists():
            self.stop_reason = 'external_stop'
        return self.stop_reason is not None

    def search(self):
        if (self.root/'engine-checkpoint-created.json').exists() and not self.state_path.exists():
            raise ValueError('Missing confirmed GEPA engine checkpoint')
        engine_dir = self.state_path.parent
        engine_dir.mkdir(parents=True, exist_ok=True)
        # Use GEPA's Pareto implementation with the same RNG as its epoch sampler.
        # Holding both objects here lets the adapter checkpoint their search state.
        with (engine_dir/'run_log.txt').open('a', encoding='utf-8') as stream:
            optimize(candidate_texts(self.experiment.base, self.mode), self.train_ids, self.validation_ids,
                     adapter=self, reflection_lm=self.reflect, run_dir=str(engine_dir), logger=SearchLogger(stream),
                     callbacks=[self], stop_callbacks=self.stop, seed=self.plan['search_seed'],
                     candidate_selection_strategy=ParetoCandidateSelector(self.rng), batch_sampler=self.sampler,
                     frontier_type=self.cfg['frontier_type'], acceptance_criterion=self.cfg['acceptance_criterion'],
                     module_selector=self.cfg['module_selector'], use_merge=self.cfg['use_merge'],
                     val_evaluation_policy=self.cfg['val_evaluation_policy'],
                     skip_perfect_score=self.cfg['skip_perfect_score'],
                     max_metric_calls=self.cfg['max_metric_calls'], raise_on_exception=True)
        self.check()
        recovery = self.root/'recovery.json'
        if recovery.exists():
            save(recovery, {**read(recovery), 'status': 'recovered'})
        training = self.costs()
        stages = [read(p) for p in sorted((self.root/'operations').rglob('request.json'))
                  if (p.parent/'completed-stage.json').exists()]
        logical_calls = sum(len(s.get('ids', [])) for s in stages)
        reflected, solved = set(), set()
        for path in sorted((self.root/'rounds').glob('*.json')):
            item = read(path)
            if item['iteration'] <= self.completed:
                solved.update(item.get('parent_batch', []))
                reflected.update(item.get('reflected_ids', []))
        solved.update(self.journal.get('parent_batch', []))
        if (self.root/'operations'/f'{self.round:04d}'/'reflection/completed-stage.json').exists():
            reflected.update(self.journal.get('reflected_ids', []))
        synthetics = set(self.train['references'])
        admissions = [read(self.root/'admissions'/event['event_id']/'admission.json') for event in self.events]
        proposed = sum(admission['generated'] for admission in admissions)
        checkpoint = self.get_adapter_state()
        return dict(status='trained', reason=self.stop_reason or 'engine_stop', completed_rounds=self.completed,
                    engine_metric_calls=self.engine_metric_calls, logical_metric_calls=logical_calls,
                    training=training,
                    final_train_sha256=self.train['sha256'], admissions=self.events,
                    generation_events=len(admissions), synthetic_proposed=proposed,
                    synthetic_admitted=len(synthetics), synthetic_solved=len(synthetics & solved),
                    synthetic_reflected=len(synthetics & reflected),
                    admission_rate=len(synthetics) / proposed if proposed else None,
                    candidates=checkpoint['candidates'])


def arm_dir(root, plan):
    return root/f"split-{plan['split_seed']}"/f"replicate-{plan['replicate_id']}"/plan['arm']


async def run_pairs(plans, run_arm, *, max_parallel_pairs):
    """Refill pair slots as they free up. Drain active pairs on failure."""
    pairs = [tuple(pair) for _, pair in groupby(plans, key=lambda plan: (plan['split_seed'], plan['replicate_id']))]
    pending = iter(pairs)
    failure = None

    async def run_one_arm(plan):
        nonlocal failure
        try:
            await run_arm(plan)
        except (Exception, asyncio.CancelledError) as exc:
            if failure is None:
                failure = exc

    async def worker():
        while failure is None:
            pair = next(pending, None)
            if pair is None:
                return
            await asyncio.gather(*(run_one_arm(plan) for plan in pair))

    await asyncio.gather(*(worker() for _ in range(min(max_parallel_pairs, len(pairs)))))
    if failure is not None:
        raise failure


async def train_arm(experiment, split, plan):
    root = arm_dir(experiment.root, plan)
    key = plan['run_id']
    path = root/'trajectory.json'
    if path.exists():
        if experiment.state['arms'].get(key, {}).get('sha256') not in (None, digest(read(path))):
            raise ValueError('Frozen GEPA trajectory changed')
        experiment.state['arms'][key] = {'status': 'trained', 'sha256': digest(read(path))}
        experiment.commit()
        return
    if experiment.state['arms'].get(key, {}).get('status') == 'trained':
        raise ValueError('Missing GEPA trajectory')
    experiment.state['arms'][key] = {'status': 'training'}
    experiment.commit()
    cancelled = threading.Event()
    task = None
    try:
        adapter = GEPAAdapter(experiment, split, root, plan, asyncio.get_running_loop(), cancelled)
        task = asyncio.create_task(asyncio.to_thread(adapter.search))
        trajectory = await asyncio.shield(task)
        immutable(path, trajectory)
    except BaseException as exc:
        cancelled.set()
        if task is not None:
            with suppress(BaseException):
                await task
        experiment.state['arms'][key] = {'status': 'interrupted', 'error': str(exc) or type(exc).__name__}
        experiment.commit()
        if isinstance(exc, SearchStopped):
            raise RuntimeError(str(exc)) from exc
        raise
    experiment.state['arms'][key] = {'status': 'trained', 'sha256': digest(trajectory)}
    experiment.commit()


async def run_comparison(experiment, service_url):
    from sql_evolution.experiment import sql_service
    from sql_evolution.gepa_reporting import evaluate_frozen, freeze_plan, report, report_pilot

    root = experiment.root
    plans = experiment.manifest['planned_runs']
    splits = {s['seed']: s for s in read(root/'split.json')}
    if experiment.state['training_frozen']:
        frozen = read(root/'holdout-plan.json')
        if digest(frozen) != experiment.state['holdout_plan_sha256']:
            raise ValueError('Frozen holdout plan changed')
        for plan in plans:
            trajectory = read(arm_dir(root, plan)/'trajectory.json')
            if experiment.state['arms'][plan['run_id']]['sha256'] != digest(trajectory):
                raise ValueError('Frozen GEPA trajectory changed')
    try:
        async with sql_service(experiment.data_dir, service_url, log_path=root/'sql-service.log') as experiment.url:
            if not experiment.state['training_frozen']:
                experiment.state.update(status='training')
                experiment.state.pop('error', None)
                experiment.commit()
                await run_pairs(plans, lambda plan: train_arm(experiment, splits[plan['split_seed']], plan),
                                max_parallel_pairs=experiment.cfg['max_parallel_pairs'])
                frozen = freeze_plan(experiment, splits, plans)
                immutable(root/'holdout-plan.json', frozen)
                experiment.state.update(training_frozen=True, status='holdout', holdout_plan_sha256=digest(frozen))
                experiment.commit()
            if experiment.cfg['training_only']:
                result = report_pilot(experiment, frozen)
            else:
                await evaluate_frozen(experiment, splits, frozen)
                result = report(experiment, splits, frozen)
    except BaseException as exc:
        experiment.state.update(status='interrupted', error=str(exc) or type(exc).__name__)
        experiment.commit()
        with suppress(Exception):
            collect(root)
        save(root/'summary.json', {'status': 'incomplete', 'error': experiment.state['error'],
                                  'planned_runs': [{**plan, **experiment.state['arms'].get(
                                      plan['run_id'], {'status': 'pending'}), 'stability_status': 'incomplete'}
                                      for plan in plans]})
        raise
    experiment.state.update(status='complete')
    experiment.state.pop('error', None)
    experiment.commit()
    return result
