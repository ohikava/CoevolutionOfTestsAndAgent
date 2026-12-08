"""Fixed-horizon paired experiment. All training precedes all holdout access."""
import argparse
import asyncio
from contextlib import asynccontextmanager, contextmanager, nullcontext
import difflib
import fcntl
import hashlib
from importlib.metadata import version as package_version
import json
import math
import os
from pathlib import Path
import platform
import sqlite3
import subprocess
import sys
import time
import tempfile
import tomllib
from uuid import uuid4
from urllib.request import urlopen

from sql_evolution.accounting import collect, execution_record, totals
from sql_evolution.agent import select_tasks, task_message
from sql_evolution.artifacts import current_version, load_version, version_hash
from sql_evolution.batch import run_batch
from sql_evolution.datasets import digest, make_gepa_split, make_split, persist_snapshot, read, save, snapshot
from sql_evolution.evaluation import Evaluator, is_solver_submission_failure
from sql_evolution.generator import DatabaseChangedError, admission_id, question_key, validate_candidates
from sql_evolution.optimizer import build_context, compare_evaluations
from sql_evolution.pi import ROOT, run_role
from sql_evolution.sql_server import DEFAULT_DATA, DatabaseService
from sql_evolution.retries import RoleExecutionError, behavior_failure

DEFAULTS = dict(arms=['static', 'dynamic'], split_seeds=[42], replicates=3,
    split_mode='task', train_fraction=.8, training_protocol='fixed_horizon',
    max_iterations=30, checkpoint_iterations=list(range(31)), holdout_target_accuracy=.8,
    target_operator='>=', min_stable_checkpoints=3, generated_per_iteration=3,
    update_policy='always_valid', max_tool_calls=100, max_turns=100,
    generation_max_tool_calls=100, generation_max_turns=100, reviewer_attempts=2,
    generation_attempts=1, candidate_repair_attempts=2, failure_policy='continue', recovery_wait_seconds=30.0, static_workers=4, dynamic_workers=4,
    rate_limit_max_attempts=10, rate_limit_wait_seconds=30.0, rate_limit_max_wait_seconds=300.0, network_max_attempts=3, network_retry_delay_seconds=2.0, logging_mode='metadata', semantic_validation_policy='independent_sql')

GEPA_ARMS = ['gepa', 'gepa_dynamic']
GEPA_MODEL_CONCURRENCY = 8
GEPA_DEFAULTS = dict(validation_fraction=.20, gepa_components='full',
                     reflection_minibatch_size=3, max_metric_calls=5000, training_only=False,
                     training_protocol='rounds', update_policy='strict_improvement',
                     max_concurrent_model_calls=GEPA_MODEL_CONCURRENCY, max_parallel_pairs=2)
GEPA_SEARCH = dict(candidate_selection_strategy='pareto', frontier_type='instance',
                   acceptance_criterion='strict_improvement', val_evaluation_policy='full_eval',
                   module_selector='round_robin', use_merge=False, mutations_per_round=1,
                   batch_sampler='epoch_shuffled', skip_perfect_score=True)


def search_seed(split_seed, replicate):
    return int(digest(['gepa-search', split_seed, replicate])[:16], 16)


def recovered_optimizer_finish(attempt, candidate, failed_ids):
    """Read the validated, successful finish for this candidate in the failed Pi invocation."""
    runtime = attempt / 'pi'
    try:
        if load_version(runtime/'candidate.json') != candidate:
            return None
        completion = read(runtime/'optimization.json')
        if not isinstance(completion, dict) or set(completion) != {'diagnosis', 'expected_effect', 'evidence_ids'}:
            return None
        for field, limit in [('diagnosis', 12000), ('expected_effect', 6000)]:
            value = completion[field]
            if not isinstance(value, str) or not value.strip() or len(value) > limit:
                return None
        ids = completion['evidence_ids']
        if (not isinstance(ids, list) or not 1 <= len(ids) <= 100
                or any(not isinstance(i, str) or i not in failed_ids for i in ids)):
            return None
        # The tool writes the completion first and the successful event after saving the candidate.
        with (runtime/'optimizer-tools.jsonl').open() as stream:
            for line in stream:
                event = json.loads(line)
                if (isinstance(event, dict) and event.get('tool') == 'finish_optimization'
                        and event.get('isError') is False and event.get('arguments') == completion
                        and isinstance(event.get('result'), dict) and event['result'].get('status') == 'candidate_ready'):
                    return {**completion, 'evidence_origin':'recovered_finish_optimization',
                            'candidate_sha256':version_hash(candidate)}
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def experiment_splits(tasks, cfg):
    splits = []
    for seed in cfg['split_seeds']:
        gepa = cfg['arms'] == GEPA_ARMS
        split = (make_gepa_split(tasks, seed, cfg['train_fraction'], cfg['validation_fraction'])
                 if gepa else make_split(tasks, seed, cfg['train_fraction'], cfg['split_mode']))
        percent = cfg.get('dataset_percent', 100)
        if percent < 100:
            key = 'train_initial' if gepa else 'train'
            full = split[key]
            ranked = sorted(full, key=lambda t: digest(['train-subset', seed, t['instance_id']]))
            count = (len(full) * percent + 99) // 100
            split[key] = sorted(ranked[:count], key=lambda t: t['instance_id'])
            if gepa:
                ids = [t['instance_id'] for t in split[key]]
                split['ids'][key] = ids
                split['ids_sha256'][key] = digest(ids)
                split['dataset_sha256'][key] = digest(split[key])
            del split['sha256']
            split['sha256'] = digest(split)
        splits.append(split)
    return splits


def configuration(path):
    supplied = tomllib.loads(Path(path).read_text())
    is_gepa = supplied.get('arms') == GEPA_ARMS
    defaults = {**DEFAULTS, **GEPA_DEFAULTS, **GEPA_SEARCH, 'failure_policy': 'strict'} if is_gepa else DEFAULTS
    unknown = set(supplied) - {'dataset_percentages', 'data_dir'} - set(defaults)
    if not is_gepa:
        unknown.discard('challenge_solved_train')
    if unknown:
        raise ValueError(f'Unknown configuration fields: {sorted(unknown)}')
    cfg = {**defaults, **supplied}
    if 'challenge_solved_train' in cfg and type(cfg['challenge_solved_train']) is not bool:
        raise ValueError('challenge_solved_train must be a boolean')
    if 'dataset_percentages' in cfg:
        sizes = cfg['dataset_percentages']
        if (not isinstance(sizes, list) or not sizes
                or any(type(n) is not int or not 1 <= n <= 100 for n in sizes)
                or sizes != sorted(set(sizes))):
            raise ValueError('dataset_percentages must be increasing integers between 1 and 100')
    if (cfg['arms'] not in (['static', 'dynamic'], GEPA_ARMS)
            or cfg['training_protocol'] != defaults['training_protocol']
            or cfg['update_policy'] != defaults['update_policy']):
        raise ValueError('Invalid paired comparison profile')
    if is_gepa:
        if (cfg['split_mode'] != 'task' or cfg['train_fraction'] != .8
                or type(cfg['validation_fraction']) not in (int, float)
                or not 0 < cfg['validation_fraction'] < 1
                or cfg['gepa_components'] not in ('prompt', 'full')
                or type(cfg['training_only']) is not bool
                or cfg['static_workers'] != cfg['dynamic_workers']
                or cfg['min_stable_checkpoints'] < 3
                or cfg['failure_policy'] != 'strict'
                or any(cfg[k] != v for k, v in GEPA_SEARCH.items())):
            raise ValueError('Invalid GEPA comparison settings')
        for k in ('reflection_minibatch_size', 'max_metric_calls', 'max_concurrent_model_calls', 'max_parallel_pairs'):
            if type(cfg[k]) is not int or cfg[k] < 1:
                raise ValueError(f'{k} must be a positive integer')
    for key in ('replicates', 'max_iterations', 'min_stable_checkpoints', 'reviewer_attempts', 'generation_attempts'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be positive integer')
    for key, upper in [('max_tool_calls',100), ('max_turns',100), ('generation_max_tool_calls',100), ('generation_max_turns',100), ('generated_per_iteration',20)]:
        if type(cfg[key]) is not int or not 1 <= cfg[key] <= upper:
            raise ValueError(f'Invalid {key}')
    if type(cfg['network_max_attempts']) is not int or not 1 <= cfg['network_max_attempts'] <= 10:
        raise ValueError('network_max_attempts must be between 1 and 10')
    delay = cfg['network_retry_delay_seconds']
    if isinstance(delay, bool) or not isinstance(delay, (int, float)) or not math.isfinite(delay) or not 0 <= delay <= 60:
        raise ValueError('network_retry_delay_seconds must be between 0 and 60')
    if type(cfg['candidate_repair_attempts']) is not int or not 0 <= cfg['candidate_repair_attempts'] <= 10:
        raise ValueError('candidate_repair_attempts must be between 0 and 10')
    if cfg['failure_policy'] not in ('continue', 'strict'):
        raise ValueError('failure_policy must be continue or strict')
    recovery_wait = cfg['recovery_wait_seconds']
    if isinstance(recovery_wait, bool) or not isinstance(recovery_wait, (int,float)) or not math.isfinite(recovery_wait) or recovery_wait < 0:
        raise ValueError('recovery_wait_seconds must be nonnegative and finite')
    for key in ('static_workers', 'dynamic_workers'):
        if type(cfg[key]) is not int or not 1 <= cfg[key] <= 64:
            raise ValueError(f'{key} must be between 1 and 64')
    if type(cfg['rate_limit_max_attempts']) is not int or not 1 <= cfg['rate_limit_max_attempts'] <= 100:
        raise ValueError('rate_limit_max_attempts must be between 1 and 100')
    for key in ('rate_limit_wait_seconds', 'rate_limit_max_wait_seconds'):
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{key} must be positive and finite')
    if cfg['rate_limit_max_wait_seconds'] < cfg['rate_limit_wait_seconds']:
        raise ValueError('rate_limit_max_wait_seconds must be >= rate_limit_wait_seconds')
    if is_gepa:
        cfg.pop('checkpoint_iterations')
    else:
        cp = cfg['checkpoint_iterations']
        if not cp or any(type(i) is not int for i in cp) or sorted(set(cp)) != cp or cp[0] != 0 or cp[-1] != cfg['max_iterations']:
            raise ValueError('Checkpoint schedule must increase from zero to horizon')
    if (not cfg['split_seeds'] or any(type(s) is not int for s in cfg['split_seeds'])
            or len(set(cfg['split_seeds'])) != len(cfg['split_seeds'])):
        raise ValueError('Unique integer split seeds required')
    if not 0 <= cfg['holdout_target_accuracy'] <= 1 or cfg['target_operator'] != '>=':
        raise ValueError('Invalid target criterion')
    if cfg['logging_mode'] not in ('metadata', 'content') or cfg['semantic_validation_policy'] != 'independent_sql':
        raise ValueError('Invalid logging/semantic policy')
    return cfg


def fingerprint(data_dir):
    files = [ROOT/'.pi/roles.toml', ROOT/'uv.lock', ROOT/'package-lock.json', ROOT/'pyproject.toml']
    for folder in (ROOT/'prompts', ROOT/'skills', ROOT/'.pi', ROOT/'src/sql_evolution', data_dir):
        files.extend(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    result = {}
    for path in sorted(set(files)):
        if path.is_file():
            with path.open('rb') as stream:
                result[str(path.resolve())] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return result


# Explicit upgrades cover orchestration and optimizer completion handling.
# Model instructions, solver SQL tooling, evaluators, data and frozen cache identities stay strict.
RUNNER_UPGRADE_FILES = {str((ROOT/'src/sql_evolution'/name).resolve()) for name in
                        ('experiment.py', 'batch.py', 'progress.py', 'retries.py', 'pi.py')}
RUNNER_UPGRADE_FILES.add(str((ROOT/'.pi/optimizer-tools.mjs').resolve()))
RUNNER_UPGRADE_FILES.add(str((ROOT/'.pi/generator-tools.mjs').resolve()))
RUNNER_UPGRADE_FILES.add(str((ROOT/'src/sql_evolution/reporting.py').resolve()))
RUNNER_UPGRADE_FILES.update(str((ROOT/'src/sql_evolution'/name).resolve()) for name in ('tracing.py','telemetry.py'))


def resume_fingerprint(directory, manifest):
    audit = directory/'runner-upgrades.json'
    expected = dict(manifest['files'])
    if audit.exists():
        history = read(audit)
        for upgrade in history:
            if upgrade['original_files_sha256'] != digest(manifest['files']):
                raise ValueError('Runner upgrade audit does not match original manifest')
            for path, change in upgrade['changes'].items():
                if path not in RUNNER_UPGRADE_FILES or expected.get(path) != change['before']:
                    raise ValueError('Invalid runner upgrade audit')
                if change['after'] is None:
                    expected.pop(path, None)
                else:
                    expected[path] = change['after']
    return expected


def upgrade_runner(directory):
    """Explicit, audited upgrade of orchestration only; never rewrite the manifest."""
    manifest = read(directory/'manifest.json')
    if 'gepa_version' in manifest:
        raise ValueError('GEPA resume requires the original runner and library versions')
    expected = resume_fingerprint(directory, manifest)
    current = fingerprint(Path(manifest['data_dir']))
    changed = {p for p in set(expected) | set(current) if expected.get(p) != current.get(p)}
    if changed - RUNNER_UPGRADE_FILES:
        raise ValueError('Cannot upgrade model/runtime/evaluator/data changes: ' +
                         ', '.join(sorted(changed - RUNNER_UPGRADE_FILES)))
    if not changed:
        return
    path = directory/'runner-upgrades.json'
    history = read(path) if path.exists() else []
    history.append({'created_at': time.time(), 'original_files_sha256':digest(manifest['files']),
        'reason':'Explicit --upgrade-runner: orchestration, optimizer completion/reserved tool budget, concurrency and retry recovery',
        'changes':{p:{'before':expected.get(p),'after':current.get(p)} for p in sorted(changed)},
        'retry_defaults':{'network_max_attempts':3,'network_retry_delay_seconds':2.0,
                          'rate_limit_max_attempts':10,'rate_limit_wait_seconds':30.0,'rate_limit_max_wait_seconds':300.0},
        'worker_defaults':{'static':4,'dynamic':4},
        'failure_policy':'continue', 'recovery_wait_seconds':30.0,
        'telemetry_delivery':'detached_process_with_local_span_spool',
        'candidate_repair_attempts':2,'reviewer_403_policy':'retry_same_request',
        'generator_recovery_policy':{'salvage_partial':True,'require_semantic_admission':True,'allow_empty':True},
        'optimizer_recovery_policy':{'candidate':'last_structurally_valid','missing_diagnosis':None},
        'optimizer_completion_policy':{'max_reminders':2,'max_extra_turns':2,'total_turn_ceiling':100,'reserved_tool_calls':3,
            'tool_budget':'accepted_actions; denied requests remain in traces'}})
    save(path, history)
    print('Runner upgrade recorded; original manifest and completed evaluations retained.', flush=True)


def prepare_inputs(data_dir):
    evaluator = Evaluator(data_dir)
    tasks = select_tasks(data_dir, limit=None)
    for task in tasks:
        task_message(task, data_dir)
        evaluator.references(task['instance_id'])
    return tasks, fingerprint(data_dir)


def prepare(directory, cfg, data_dir, *, config_source=None, inputs=None):
    directory.mkdir(parents=True, exist_ok=False)
    tasks, files = inputs if inputs is not None else prepare_inputs(data_dir)
    splits = experiment_splits(tasks, cfg)
    save(directory/'split.json', splits)
    save(directory/'config.json', cfg)
    original_config_hash = None
    if cfg['arms'] == GEPA_ARMS and config_source is not None:
        content = Path(config_source).read_bytes()
        (directory/'config.toml').write_bytes(content)
        original_config_hash = hashlib.sha256(content).hexdigest()
    version = current_version(ROOT)
    save(directory/'initial-version.json', version)
    def command(*args):
        try:
            return subprocess.check_output(args, cwd=ROOT, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    gepa = cfg['arms'] == GEPA_ARMS
    planned = [dict(split_seed=s['seed'], replicate_id=r, arm=a,
                    **({'search_seed':search_seed(s['seed'], r), 'run_id':f"{directory.name}:{s['seed']}:{r}:{a}"}
                       if gepa else {}))
               for s in splits for r in range(cfg['replicates']) for a in cfg['arms']]
    save(directory/'manifest.json', dict(experiment_id=directory.name, config_sha256=digest(cfg),
        files=files, git_sha=command('git','rev-parse','HEAD'),
        git_dirty=command('git','status','--porcelain'), python=platform.python_version(),
        node=node_version(),
        initial_agent_sha256=version_hash(version), data_dir=str(data_dir.resolve()),
        runtime=tomllib.loads((ROOT/'.pi/roles.toml').read_text()),
        cost_allocation='Each arm pays its own baseline and checkpoint evaluation; no shared model executions.',
        planned_runs=planned, **({'gepa_version':package_version('gepa'), 'planned_runs_sha256':digest(planned),
                                 'original_config_sha256':original_config_hash,
                                 'splits_sha256':digest(splits),
                                 'python_packages':installed_packages()} if gepa else {})))
    save(directory/'state.json', {'status':'prepared', 'training_frozen':False, 'arms':{}})


def installed_packages():
    from importlib.metadata import distributions
    return {d.metadata['Name']: d.version for d in distributions()}


def node_version():
    try:
        return subprocess.check_output([str(ROOT/'node_modules/node/bin/node'), '--version'], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


@asynccontextmanager
async def sql_service(data_dir, existing=None, *, log_path=None):
    if existing:
        with urlopen(existing+'/health', timeout=5) as response:
            health = json.load(response)
        service = DatabaseService(data_dir)
        hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k,p in service.paths.items()}
        if health.get('read_only') is not True or health.get('database_sha256') != hashes:
            raise ValueError('SQL service data identity mismatch')
        yield existing
        return
    # A never-drained stderr pipe can fill and block the SQL server in long runs.
    log = Path(log_path).open('ab') if log_path else tempfile.TemporaryFile()
    process = None
    try:
        process = await asyncio.create_subprocess_exec(sys.executable, '-u', '-m', 'sql_evolution.sql_server',
            '--data-dir', str(data_dir), '--port', '0', stdout=asyncio.subprocess.PIPE, stderr=log)
        line = (await asyncio.wait_for(process.stdout.readline(), 15)).decode()
        import re
        match = re.search(r'http://127.0.0.1:\d+', line)
        if not match:
            raise RuntimeError('SQL service failed to start: '+line)
        url = match.group()
        with urlopen(url+'/health', timeout=5) as response:
            if not json.load(response).get('read_only'):
                raise RuntimeError('SQL service is not read-only')
        yield url
    finally:
        if process is not None and process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 5)
            except TimeoutError:
                process.kill()
                await process.wait()
        log.close()


class Experiment:
    def __init__(self, directory, *, role_runner=run_role, langfuse=False, static_workers=None, dynamic_workers=None):
        self.root = Path(directory).resolve()
        self.cfg = read(self.root/'config.json')
        self.manifest = read(self.root/'manifest.json')
        manifest_data = Path(self.manifest['data_dir'])
        self.data_dir = manifest_data if manifest_data.exists() else DEFAULT_DATA.resolve()
        self.role_runner = role_runner
        self.langfuse = langfuse
        self.state = read(self.root/'state.json')
        self._ledger = None
        from sql_evolution.retries import RateLimitGate
        self.rate_limit_gate = RateLimitGate()
        self.model_slots = (asyncio.Semaphore(self.cfg.get('max_concurrent_model_calls', GEPA_MODEL_CONCURRENCY))
                            if self.cfg['arms'] == GEPA_ARMS else nullcontext())
        self.workers = {arm: override if override is not None else self.cfg.get(f'{kind}_workers', 4)
                        for arm, kind, override in zip(self.cfg['arms'], ('static', 'dynamic'),
                                                      (static_workers, dynamic_workers), strict=True)}
        if any(type(n) is not int or not 1 <= n <= 64 for n in self.workers.values()):
            raise ValueError('Worker counts must be between 1 and 64')
        self.base = read(self.root/'initial-version.json')
        if digest(self.cfg) != self.manifest['config_sha256'] or version_hash(self.base) != self.manifest['initial_agent_sha256']:
            raise ValueError('Configuration or initial version integrity mismatch')
        expected = experiment_splits(select_tasks(self.data_dir, limit=None), self.cfg)
        if read(self.root/'split.json') != expected:
            raise ValueError('Split integrity mismatch')
        if self.cfg['arms'] == GEPA_ARMS:
            if (digest(expected) != self.manifest['splits_sha256']
                    or digest(self.manifest['planned_runs']) != self.manifest['planned_runs_sha256']
                    or self.manifest['gepa_version'] != package_version('gepa')
                    or set(self.workers.values()) != {self.cfg['static_workers']}):
                raise ValueError('GEPA runtime, split or worker settings differ from the manifest')
            env_diffs = []
            if self.manifest['python'] != platform.python_version():
                env_diffs.append(f"python {self.manifest['python']} -> {platform.python_version()}")
            if self.manifest['node'] != node_version():
                env_diffs.append(f"node {self.manifest['node']} -> {node_version()}")
            if self.manifest['python_packages'] != installed_packages():
                env_diffs.append('python_packages')
            if env_diffs:
                print(f"[resume] warning: runtime environment differs from manifest ({', '.join(env_diffs)})",
                      file=sys.stderr, flush=True)
        if original := self.manifest.get('original_config_sha256'):
            if hashlib.sha256((self.root/'config.toml').read_bytes()).hexdigest() != original:
                raise ValueError('Original GEPA configuration changed')

    def commit(self):
        save(self.root/'state.json', self.state)

    def ledger(self):
        """Reconcile prior attempts once on restart, then index completed attempts in memory."""
        if self._ledger is None:
            self._ledger = {r['execution_id']: r for r in collect(self.root, publish=False)}
        return self._ledger

    def publish_ledger(self):
        save(self.root/'ledger.json', sorted(self.ledger().values(), key=lambda r: r['artifact_path']))

    @property
    def resilient(self):
        return self.cfg.get('failure_policy', 'continue') == 'continue'

    def phase_failure(self, role, error, directory):
        value = {'role':role, 'status':'failed', 'error':str(error),
                 'artifact_path':str(getattr(error, 'directory', directory))}
        print(f"[recovery] {role}: {error}; preserving artifacts and continuing", flush=True)
        save(directory, value)
        return value

    async def recovery_wait(self, error, metadata, directory):
        pause = self.cfg.get('recovery_wait_seconds', 30.0)
        key = f"{metadata.get('split_seed')}:{metadata.get('replicate_id')}:{metadata.get('arm')}"
        arm = self.state['arms'].setdefault(key, {'status':'training'})
        if arm.get('status') == 'error':
            arm['status'] = 'waiting_retry'
        arm.setdefault('waiting', {})[str(directory)] = {'error':str(error), 'phase':metadata.get('phase'),
            'task_id':metadata.get('task_id'), 'retry_in_seconds':pause}
        self.commit()
        with (self.root/'recovery-events.jsonl').open('a') as output:
            output.write(json.dumps({'time':time.time(),'metadata':metadata,'error':str(error),
                                     'directory':str(directory),'retry_in_seconds':pause})+'\n')
        print(f"[recovery] {metadata.get('arm', 'experiment')} {metadata.get('task_id') or metadata.get('phase')}: "
              f"{error}; waiting {pause:g}s and retrying saved stage", flush=True)
        await asyncio.sleep(pause)

    def clear_wait(self, metadata, directory):
        key = f"{metadata.get('split_seed')}:{metadata.get('replicate_id')}:{metadata.get('arm')}"
        waiting = self.state['arms'].get(key, {}).get('waiting', {})
        if str(directory) in waiting:
            waiting.pop(str(directory))
            self.commit()

    async def execute(self, role, message, directory, *, metadata, **kwargs):
        from sql_evolution.retries import transient_error, rate_limited, retry_after_seconds, forbidden_error
        maximum = self.cfg.get('network_max_attempts', 3)
        delay = self.cfg.get('network_retry_delay_seconds', 2.0)
        rate_maximum = self.cfg.get('rate_limit_max_attempts', 10)
        rate_base = self.cfg.get('rate_limit_wait_seconds', 30.0)
        rate_cap = self.cfg.get('rate_limit_max_wait_seconds', 300.0)
        # Reuse partial artifacts from an earlier exhausted role instead of buying a restart.
        if self.resilient and role in ('optimizer','generator','reviewer') and not (directory/'completed.json').exists():
            prior = sorted(directory.glob('attempt-*'))
            if prior:
                result_path = prior[-1]/'result.json'
                if not result_path.exists():
                    result_path = prior[-1]/'pi/result.json'
                if result_path.exists():
                    saved = read(result_path)
                    if saved.get('status') == 'error' and behavior_failure(saved.get('error','')):
                        raise RoleExecutionError(role, RuntimeError(saved['error']), prior[-1])
        network_attempt = 1
        rate_attempt = 1
        while True:
            try:
                async with self.model_slots:
                    # A peer can receive a 429 while this attempt is queued for a slot.
                    await self.rate_limit_gate.wait()
                    outcome = await self._execute_attempt(role, message, directory,
                        metadata={**metadata, 'network_attempt':network_attempt,
                                  'network_max_attempts':maximum, 'rate_limit_attempt':rate_attempt,
                                  'rate_limit_max_attempts':rate_maximum}, **kwargs)
                self.clear_wait(metadata, directory)
                return outcome
            except (RuntimeError, OSError, TimeoutError, ValueError) as exc:
                who = f"{metadata.get('arm', role)} {metadata.get('task_id') or metadata.get('phase', role)}"
                if forbidden_error(exc):
                    print(f"[retry] HTTP 403: {who}; retrying the SAME request, "
                          f"attempt {network_attempt}/{maximum}",flush=True)
                    if network_attempt >= maximum:
                        if not self.resilient:
                            raise
                        await self.recovery_wait(exc,metadata,directory)
                        network_attempt = 1
                    else:
                        await asyncio.sleep(min(60,delay * 2 ** (network_attempt - 1)))
                        network_attempt += 1
                    continue
                if rate_limited(exc):
                    retry_after = retry_after_seconds(exc)
                    pause = max(retry_after or 0, min(rate_cap, rate_base * 2 ** (rate_attempt - 1)))
                    self.rate_limit_gate.defer(pause)
                    print(f"[rate-limit] HTTP 429 / Too Many Requests: {who}; "
                          f"all workers pause for {pause:g}s; attempt {rate_attempt}/{rate_maximum}", flush=True)
                    if rate_attempt >= rate_maximum:
                        if not self.resilient:
                            raise
                        print('[recovery] rate-limit retry batch exhausted; cooldown continues, branch remains active',flush=True)
                        rate_attempt = 0
                    rate_attempt += 1
                    continue
                if not transient_error(exc) or network_attempt >= maximum:
                    if not self.resilient:
                        raise
                    if isinstance(exc, RoleExecutionError) and role in ('optimizer','generator','reviewer') and not transient_error(exc):
                        # Operational role failure is handled by its stage, never passed off as success.
                        text = str(exc).lower()
                        if not any(s in text for s in ('api key','api_key','unauthorized','forbidden','credits','funds','payment','authentication')):
                            raise
                    await self.recovery_wait(exc, metadata, directory)
                    network_attempt = 1
                    continue
                pause = min(60, delay * 2 ** (network_attempt - 1))
                print(f"[retry] {who}: {type(exc).__name__}: {exc}; "
                      f"retry {network_attempt + 1}/{maximum} in {pause:g}s", flush=True)
                network_attempt += 1
                await asyncio.sleep(pause)

    async def _execute_attempt(self, role, message, directory, *, metadata, **kwargs):
        ledger = self.ledger() if self.cfg['arms'] != GEPA_ARMS else None
        directory.mkdir(parents=True, exist_ok=True)
        done = directory/'completed.json'
        if done.exists():
            value = read(done)
            exec_dir = Path(value['execution_dir'])
            if not exec_dir.exists():
                relocated = directory / exec_dir.name
                if relocated.exists():
                    exec_dir = relocated
            return value['result'], exec_dir
        attempts = sorted(directory.glob('attempt-*'))
        if attempts:
            prior=attempts[-1]
            saved=prior/'pi/result.json'
            if saved.exists():
                try:
                    recovered=read(saved)
                except json.JSONDecodeError:
                    recovered={}
                if recovered.get('status')=='completed' and recovered.get('answer'):
                    recovered['execution_id']=read(prior/'execution.json')['execution_id']
                    for p in (prior/'pi').iterdir():
                        if p.is_file():
                            (prior/p.name).write_bytes(p.read_bytes())
                    save(prior/'result.json',recovered)
                    save(done,{'result':recovered,'execution_dir':str(prior)})
                    if ledger is not None:
                        ledger[recovered['execution_id']] = execution_record(prior, read(prior/'execution.json'))
                    return recovered,prior
        attempt = len(attempts)+1
        target = directory/f'attempt-{attempt:04d}'
        # run_role creates the target itself; reserve an execution marker beside it first.
        target.mkdir()
        execution_id = uuid4().hex
        meta = {'checkpoint_iteration': None, 'task_id': None, 'task_source': None, 'metric_version': None,
                'dataset_version': None, 'agent_version': None, **metadata, 'execution_id': execution_id, 'attempt': attempt, 'role': role,
                'experiment_id': self.root.name, 'started_at': time.time()}
        save(target/'execution.json', meta)
        runtime_dir = target/'pi'
        started = time.monotonic()
        from sql_evolution.tracing import experiment_context
        token = experiment_context.set(meta)
        from sql_evolution.tracing import session_id
        session_token = session_id.set(f"{self.root.name}:{meta.get('split_seed')}:{meta.get('replicate_id')}:{meta.get('arm')}")
        try:
            result = await self.role_runner(role, message, run_dir=runtime_dir, **kwargs)
            result['execution_id'] = execution_id
            save(target/'result.json', result)
            # Expose fixed model artifacts at attempt root; retain original RPC directory.
            for p in runtime_dir.iterdir():
                if p.is_file() and p.name != 'result.json':
                    (target/p.name).write_bytes(p.read_bytes())
            save(done, {'result':result, 'execution_dir':str(target)})
            return result, target
        except (RuntimeError, OSError, TimeoutError, ValueError) as exc:
            try:
                failed = read(runtime_dir/'result.json') if (runtime_dir/'result.json').exists() else {}
            except json.JSONDecodeError:
                failed = {}
            failed.update(status='error',error=str(exc) or type(exc).__name__)
            save(target/'result.json',failed)
            for name in ('events.jsonl', 'sql-tools.jsonl', 'generator-tools.jsonl', 'candidate.json',
                         'optimization.json', 'candidates.json', 'generation.json'):
                if (runtime_dir/name).exists():
                    (target/name).write_bytes((runtime_dir/name).read_bytes())
            # Only explicit solver budget/missing-submission failures are scored zero.
            if role == 'agent' and is_solver_submission_failure(exc):
                result = read(target/'result.json') if (target/'result.json').exists() else {}
                result.update(status='solver_failure', error=str(exc), execution_id=execution_id)
                save(target/'result.json', result)
                save(done, {'result':result, 'execution_dir':str(target)})
                return result, target
            raise RoleExecutionError(role, exc, target) from exc
        finally:
            session_id.reset(session_token)
            experiment_context.reset(token)
            meta['duration_seconds'] = time.monotonic()-started
            save(target/'execution.json', meta)
            if ledger is not None:
                ledger[execution_id] = execution_record(target, meta)

    async def batch(self, dataset, version, directory, meta, cached=None):
        from sql_evolution.batch import BatchEvaluationError
        while True:
            try:
                result = await run_batch(dataset['tasks'], dataset['references'], output_dir=directory,
                    agent_version=version, data_dir=self.data_dir, service_url=self.url, execute=self.execute,
                    metadata={**meta,'dataset_version':dataset['sha256']}, provenance=dataset['provenance'],
                    max_tool_calls=self.cfg['max_tool_calls'], max_turns=self.cfg['max_turns'],
                    langfuse=self.langfuse, cached=cached, environment_hash=digest(self.manifest['files']),
                    workers=self.workers[meta['arm']])
                self.clear_wait(meta,directory)
                return result
            except BatchEvaluationError as exc:
                if not self.resilient:
                    raise
                await self.recovery_wait(exc, meta, directory)


    def training_records(self, meta):
        return [r for r in self.ledger().values()
                if all(r.get(k) == meta[k] for k in ('split_seed', 'replicate_id', 'arm'))
                and r.get('phase') != 'checkpoint_holdout']

    async def review_stage(self, stage, payload, directory, meta, stage_errors, parse, attempts):
        reason = 'Missing reviewer response'
        limit = self.cfg['reviewer_attempts']
        for number in range(1, limit + 1):
            target = directory/f'{stage}-{number-1}'
            log = {'review_stage':stage, 'review_attempt':number,
                   'artifact_path':str(target.relative_to(directory.parent))}
            attempts.append(log)
            message = json.dumps({**payload, 'stage': stage}, ensure_ascii=False)
            try:
                response, _ = await self.execute('reviewer', message, target,
                    metadata={**meta, 'phase':'semantic_validation', 'review_stage':stage, 'review_attempt':number},
                    langfuse=self.langfuse)
            except RoleExecutionError as exc:
                if not self.resilient:
                    raise
                stage_errors.append(self.phase_failure('reviewer', exc, target/'failure.json'))
                reason = 'reviewer_failed: ' + str(exc)
                log.update(status='reviewer_error', error=reason)
                continue
            try:
                answer = response.get('answer')
                if not isinstance(answer, str):
                    raise ValueError('Expected a JSON response')
                value = json.loads(answer.strip().removeprefix('```json').removesuffix('```'))
                if not isinstance(value, dict):
                    raise ValueError('Expected a JSON object')
                result = parse(value)
            except (ValueError, KeyError, TypeError, sqlite3.Error) as exc:
                reason = str(exc)
                log.update(status='reviewer_error', error=reason)
                if stage == 'critique':
                    payload = {**payload, 'prior_review_error':reason}
                continue
            log.update(status='completed', result=result)
            if stage == 'solve':
                # A second blind solve receives exactly the same question and schema.
                agrees = all(result['dataset_matches'].values())
            else:
                agrees = result['approved']
                if not agrees:
                    payload = {**payload, 'prior_critique':result}
            if agrees or number == limit:
                return result
        raise ValueError(reason)

    async def review_candidate(self, candidate, context, directory, meta, service, stage_errors, identities=None):
        """A rejection is repair feedback; provider 403s never become content decisions."""
        from sql_evolution.evaluation import compare_cases, compare_rows
        from sql_evolution.retries import forbidden_error
        key = digest(candidate)
        candidate_path = f'review-candidates/{key}.json'
        save(directory/candidate_path, candidate)
        if identities is not None:
            task_id = admission_id(meta['event_id'], candidate)
            if identities.setdefault(task_id, key) != key:
                raise RuntimeError(f'Conflicting synthetic task ID before review: {task_id}')
        path = directory/f'review-{key}.json'
        if path.exists():
            cached = read(path)
            transport_403 = cached.get('reason','').startswith('reviewer_failed:') and forbidden_error(RuntimeError(cached.get('reason','')))
            if not transport_403 and cached.get('review_protocol') == 'blind-sql-v2':
                return cached
            save(directory/'review-history'/f'{key}-legacy.json',cached)
        question = candidate.get('question') if isinstance(candidate, dict) else None
        decision = {'question':question if isinstance(question, str) else '',
                    'status':'rejected', 'review_protocol':'blind-sql-v2', 'candidate_sha256':key,
                    'candidate_path':candidate_path, 'review_attempts':[]}
        try:
            validation_context = {**context, 'count': 1}
            if identities is not None:
                db = candidate.get('db') if isinstance(candidate, dict) else None
                hashes = context['database_sha256']
                validation_context['database_sha256'] = {db: hashes[db]} if isinstance(db, str) and db in hashes else {}
            checked = validate_candidates([candidate], validation_context, service)[0]
            decision['stages'] = ['execution_checked']
            fixture = candidate.get('fixture')
            schema = service.schema(candidate['db'])
            review_dir = directory/f'reviewer-v2-{key}'
            reference = [checked['reference_execution']]
            counterexample = [checked['counterexample_execution']]
            if fixture is not None:
                reference.append(checked['fixture_reference_execution'])
                counterexample.append(checked['fixture_counterexample_execution'])
            datasets = ['original'] if fixture is None else ['original', 'fixture']

            def preview(result):
                # The comparisons use every returned row. Limit model input separately.
                return {'row_count':result['row_count'], 'rows_preview':[
                    [str(cell)[:160] if isinstance(cell, (str, dict)) else cell for cell in row[:6]]
                    for row in result['rows'][:3]]}

            evidence = {
                name: {'reference':preview(ref), 'counterexample':preview(wrong),
                       'counterexample_matches_reference':compare_rows(wrong, ref)}
                for name, ref, wrong in zip(datasets, reference, counterexample, strict=True)
            }
            if 'range_coverage' in checked:
                evidence['fixture']['range_coverage'] = checked['range_coverage']
            decision['execution_evidence'] = evidence

            def solve(value):
                sql = value.get('independent_sql')
                if not isinstance(sql, str) or not sql.strip():
                    raise ValueError('Expected nonempty independent_sql')
                results = service.query_cases(candidate['db'], sql, fixture)
                return {'independent_sql':sql,
                        'dataset_matches':dict(zip(datasets, compare_cases(results, reference), strict=True))}

            def critique(value):
                if (type(value.get('approved')) is not bool or not isinstance(value.get('reason'), str)
                        or not value['reason'].strip()):
                    raise ValueError('Expected approved and a nonempty reason')
                result = {'approved':value['approved'], 'reason':value['reason']}
                if result['approved'] and conflicting_solutions:
                    resolution = value.get('disagreement_resolution')
                    if not isinstance(resolution, str) or not resolution.strip():
                        raise ValueError('Explain which interpretation resolves the conflicting blind solutions '
                                         'in disagreement_resolution before approving.')
                    result['disagreement_resolution'] = resolution
                if not result['approved']:
                    defect = value.get('defect_type')
                    if defect == 'execution_failure':
                        raise ValueError('Both supplied queries executed in SQLite on every review dataset. '
                                         'Reconsider the claimed execution failure using execution_evidence.')
                    if defect == 'counterexample_result_differs':
                        raise ValueError('A different counterexample result is required. Assess whether its '
                                         'specific mutation represents a plausible error on this question.')
                    if defect not in ('question', 'reference_semantics', 'counterexample_semantics',
                                      'fixture', 'output_contract'):
                        raise ValueError('Identify the specific semantic defect in the supplied task.')
                    result['defect_type'] = defect
                return result

            independent = await self.review_stage('solve', {
                'question': candidate['question'], 'db': candidate['db'], 'schema': schema,
            }, review_dir, meta, stage_errors, solve, decision['review_attempts'])
            replayed = service.query_cases(candidate['db'], candidate['reference_sql'], fixture)
            replay_matches = compare_cases(replayed, reference)
            stable = all(replay_matches)
            decision['reference_execution_stable'] = stable
            for name, replay in zip(datasets, replay_matches, strict=True):
                evidence[name]['reference_replay_matches'] = replay
            for name, matched in independent['dataset_matches'].items():
                evidence[name]['independent_matches_reference'] = matched
            matches = all(independent['dataset_matches'].values())
            decision['independent_result_matches_reference'] = matches
            solutions = [attempt['result'] for attempt in decision['review_attempts'] if attempt['status'] == 'completed']
            conflicting_solutions = matches and any(not all(s['dataset_matches'].values()) for s in solutions)
            critique_payload = {**candidate, 'schema':schema, 'execution_evidence':evidence,
                                'blind_solutions':solutions}
            review = await self.review_stage('critique', critique_payload, review_dir, meta, stage_errors,
                                             critique, decision['review_attempts'])
            review = {**review, 'independent_sql':independent['independent_sql']}
            codes = [] if review['approved'] else ['reviewer_rejected']
            if not matches:
                codes.append('independent_sql_result_mismatch')
            if not stable:
                codes.append('unstable_reference_execution')
            reason = review['reason']
            if codes and review['approved']:
                reason = ', '.join(codes) + '; reviewer explanation: ' + reason
            decision.update(status='rejected' if codes else 'admitted', review=review, reason=reason,
                independent_result_matches_reference=matches, reference_execution_stable=stable,
                rejection_codes=codes, stages=['execution_checked','semantic_checked'])
        except (ValueError,KeyError,TypeError,sqlite3.Error) as exc:
            if identities is not None and isinstance(exc, DatabaseChangedError):
                raise
            attempts = decision['review_attempts']
            reviewer_error = attempts and attempts[-1].get('status') == 'reviewer_error'
            code = 'reviewer_error' if reviewer_error else 'candidate_validation_error'
            decision.update(reason=str(exc), rejection_codes=[code])
        save(path,decision)
        return decision

    async def repair_candidate(self,candidate,decision,context,directory,meta,service,stage_errors,fixed_questions,
                               identities=None):
        """Bounded author revision with durable feedback and independent re-review."""
        origin = digest(candidate)
        own_questions = set()
        history = []
        for attempt in range(self.cfg.get('candidate_repair_attempts',2)):
            if decision['status'] == 'admitted' or 'reviewer_error' in decision.get('rejection_codes', ()):
                break
            repair_dir = directory/'repairs'/origin/f'{attempt+1}'
            result_path = repair_dir/'repair-result.json'
            if result_path.exists():
                saved = read(result_path)
                candidate,decision = saved['candidate'],saved['decision']
                history.append(saved['summary'])
                continue
            question = decision.get('question')
            question = question if isinstance(question,str) else ''
            own_key = question_key(question)
            own_questions.add(own_key)
            existing = [q for q in context['existing_questions']
                        if question_key(q) not in own_questions or question_key(q) in fixed_questions]
            rejection = {k: decision[k] for k in ('question','status','reason','rejection_codes','execution_evidence',
                         'independent_result_matches_reference','reference_execution_stable') if k in decision}
            if 'review' in decision:
                rejection['review'] = {k: decision['review'][k] for k in ('approved','reason','defect_type')
                                       if k in decision['review']}
            feedback = {'rejected_candidate':candidate,'rejection':rejection,'repair_attempt':attempt+1,
                'instruction':'Correct the concrete defects in the question, reference SQL, counterexample, fixture, or range check. '
                    'Preserve the intended skill and allowed parent database. You may retain the question text '
                    'if only SQL is wrong. An independent-result mismatch leaves the correct interpretation '
                    'unresolved. Check the question and SQL against the data before changing them. Admission still '
                    'requires a new independent review. Submit exactly one corrected case with add_case and finish_generation.'}
            feedback['allowed_parent_failures'] = [{'instance_id':c['instance_id'],'db':c['db']}
                for c in context['cases'] if c['evaluation']['score']==0]
            repair_context = {**context,'count':1,'allow_partial':True,'existing_questions':existing,
                              'repair_feedback':feedback}
            save(repair_dir/'feedback.json',feedback)
            print(f"[repair] returning rejected candidate to generator ({attempt+1}/"
                  f"{self.cfg.get('candidate_repair_attempts',2)}): {decision.get('reason','invalid candidate')}",flush=True)
            source_path = repair_dir/'source.json'
            if source_path.exists():
                target = Path(read(source_path)['artifact_path'])
            else:
                try:
                    _,target = await self.execute('generator','Repair this rejected development task. '
                        'Preserve the intended task; resolve the reported defect. Use add_case to save the corrected version '
                        'and finish_generation to submit it.\n'+
                        json.dumps(feedback,ensure_ascii=False),repair_dir/'generator',
                        metadata={**meta,'phase':'generation_repair','repair_attempt':attempt+1},
                        generator_context=repair_context,langfuse=self.langfuse)
                except RoleExecutionError as exc:
                    if not self.resilient:
                        raise
                    target = exc.directory
                    stage_errors.append(self.phase_failure('generator_repair',exc,repair_dir/'failure.json'))
                save(source_path,{'artifact_path':str(target)})
            path = target/'candidates.json'
            if not path.exists():
                path = target/'pi/candidates.json'
            try:
                revised = read(path) if path.exists() else []
                if not isinstance(revised,list) or len(revised) != 1:
                    raise ValueError('Repair generator must save exactly one corrected candidate')
                if digest(revised[0]) == digest(candidate):
                    raise ValueError('Repair returned the unchanged rejected candidate; address the rejection')
                new_candidate = revised[0]
                new_decision = await self.review_candidate(new_candidate,repair_context,directory,meta,service,
                                                           stage_errors,identities)
            except (ValueError,KeyError,TypeError,OSError) as exc:
                if identities is not None and isinstance(exc, (DatabaseChangedError, OSError)):
                    raise
                new_candidate = candidate
                new_decision = {'question':question,'status':'rejected','reason':str(exc),
                                'rejection_codes':['repair_error']}
            entry = {'attempt':attempt+1,'before_sha256':digest(candidate),'after_sha256':digest(new_candidate),
                     'reason_before':decision.get('reason'),'status':new_decision['status'],
                     'reason_after':new_decision.get('reason'),'artifact_path':str(repair_dir),
                     'before_codes':decision.get('rejection_codes',[]),'after_codes':new_decision.get('rejection_codes',[]),
                     'before_candidate_path':f'review-candidates/{digest(candidate)}.json',
                     'after_candidate_path':f'review-candidates/{digest(new_candidate)}.json'}
            candidate,decision = new_candidate,new_decision
            save(result_path,{'candidate':candidate,'decision':decision,'summary':entry})
            history.append(entry)
        return candidate,decision,history

    async def generation(self, context, version, directory, meta, dataset, iteration, *, accepted=None, reserved_ids=(),
                         source_round=None):
        finished = directory/'admission.json'
        if finished.exists():
            return read(finished)
        service = DatabaseService(self.data_dir)
        source_round = source_round or directory.parent
        context = {**context, 'candidate':version,
            'optimization': accepted['optimization'] if accepted else read(source_round/'optimization.json'),
            'url':self.url, 'count':self.cfg['generated_per_iteration'], 'allow_partial': True,
            'max_tool_calls':self.cfg['generation_max_tool_calls'], 'max_turns':self.cfg['generation_max_turns'],
            'databases': sorted({t['db'] for t in dataset['tasks']}),
            'existing_questions':[t['question'] for t in dataset['tasks']],
            'changes':accepted['diff'] if accepted else (source_round/'changes.diff').read_text()}
        history_path = directory.parent.parent/'generation-history.json'
        history = list(accepted['history']) if accepted else read(history_path) if history_path.exists() else []
        if accepted:
            context.update(event_id=accepted['event_id'], train_snapshot_sha256=dataset['sha256'],
                           databases=accepted['databases'])
        if accepted:
            context['database_sha256'] = {
                db: self.manifest['files'][str(service.paths[db].resolve())] for db in context['databases']}
        else:
            context['database_sha256'] = {}
            for db in context['databases']:
                with service.paths[db].open('rb') as stream:
                    context['database_sha256'][db] = hashlib.file_digest(stream, 'sha256').hexdigest()
        historical_questions = {question_key(h['question']) for h in history}
        event_questions = []
        identities = None
        if accepted:
            identities = dict.fromkeys([*dataset['provenance'], *reserved_ids])
            identities.update({i: digest(ref) for i, ref in dataset['references'].items()})
        context['existing_questions'] += [h['question'] for h in history]
        def history_item(item):
            # Archived reviewer explanations can quote the solution. Only the current
            # author's repair receives that critique. Prior generations supply lineage.
            prior = {'question': item['question']}
            if item.get('status') in ('admitted', 'rejected'):
                prior['status'] = item['status']
            if isinstance(item.get('event_id'), str):
                prior['event_id'] = item['event_id']
            if 'outcome' in item:
                prior['outcome'] = 'admitted' if item['outcome'] == 'admitted' else 'rejected'
            if isinstance(item.get('rejection_codes'), list):
                prior['rejection_codes'] = [c for c in item['rejection_codes'] if c in
                    ('reviewer_rejected','independent_sql_result_mismatch','unstable_reference_execution')]
            return prior
        context['rejection_history'] = [history_item(item) for item in history]
        admitted, rejected, stage_errors = [], [], []
        seen = {question_key(q) for q in context['existing_questions']}
        for attempt in range(self.cfg['generation_attempts']):
            context['count'] = self.cfg['generated_per_iteration'] - len(admitted)
            attempt_dir = directory/f'generation-{attempt}'
            outcome_path = attempt_dir/'stage-outcome.json'
            if outcome_path.exists():
                outcome = read(outcome_path)
                target = Path(outcome['artifact_path'])
                if outcome.get('error'):
                    stage_errors.append(outcome)
            else:
                try:
                    _, target = await self.execute('generator', 'Generate development cases from this context.\n'+json.dumps({k:v for k,v in context.items() if k not in ('cases','version','candidate')}, ensure_ascii=False),
                        attempt_dir, metadata={**meta,'phase':'generation','generation_attempt':attempt+1},
                        generator_context=context, langfuse=self.langfuse)
                    outcome = {'status':'completed','artifact_path':str(target)}
                except RoleExecutionError as exc:
                    if not self.resilient:
                        raise
                    target = exc.directory
                    outcome = self.phase_failure('generator',exc,attempt_dir/'failure.json')
                    outcome['status'] = 'partial'
                    stage_errors.append(outcome)
                save(outcome_path,outcome)
            candidate_path = target/'candidates.json'
            if not candidate_path.exists():
                candidate_path = target/'pi/candidates.json'
            try:
                candidates = read(candidate_path) if candidate_path.exists() else []
                if not isinstance(candidates,list):
                    raise ValueError('Generator candidates must be a list')
            except (ValueError,OSError) as exc:
                if not self.resilient:
                    raise
                stage_errors.append(self.phase_failure('generator_artifacts',exc,attempt_dir/'artifact-failure.json'))
                candidates = []
            for candidate in candidates:
                if len(admitted) == self.cfg['generated_per_iteration']:
                    break
                original_key = digest(candidate)
                question = candidate.get('question','') if isinstance(candidate,dict) else ''
                if not isinstance(question, str):
                    question = ''
                if question_key(question) in seen:
                    save(directory/'review-candidates'/f'{original_key}.json',candidate)
                    decision = {'question':question,'status':'rejected','reason':'duplicate_accumulated_train_or_generation',
                                'rejection_codes':['duplicate_question']}
                else:
                    decision = await self.review_candidate(candidate,context,directory,meta,service,stage_errors,identities)
                fixed_questions = {question_key(t['question']) for t in dataset['tasks']}
                fixed_questions.update(question_key(a['task']['question']) for a in admitted)
                if accepted:
                    fixed_questions.update(historical_questions | seen)
                candidate,decision,repairs = await self.repair_candidate(candidate,decision,context,directory,
                    meta,service,stage_errors,fixed_questions,identities)
                decision = {**decision,'repair_history':repairs,'original_candidate_sha256':original_key}
                key = digest(candidate)
                seen.add(question_key(question))
                if isinstance(candidate,dict) and isinstance(candidate.get('question'),str):
                    seen.add(question_key(candidate['question']))
                # Deterministic IDs make a resumed admission idempotent.
                task_id = (admission_id(accepted['event_id'], candidate) if accepted else
                           'syn-'+digest([meta['split_seed'],meta['replicate_id'],iteration,key])[:24])
                if decision['status'] == 'admitted':
                    admitted.append({'task':{'instance_id':task_id,'db':candidate['db'],'question':candidate['question']},
                        'reference':candidate, 'provenance':{'source':'synthetic','parent_failure_ids':candidate['parent_failure_ids'],
                        'created_iteration':iteration,'agent_version':version_hash(version),'review_status':'admitted',
                        'review':decision}})
                else:
                    candidate_path = f'review-candidates/{key}.json'
                    save(directory/candidate_path,candidate)
                    rejected.append({**decision, 'candidate_sha256':key, 'candidate_path':candidate_path})
                if isinstance(candidate,dict) and isinstance(candidate.get('question'),str):
                    context['existing_questions'].append(candidate['question'])
                    if accepted:
                        event_questions.append(candidate['question'])
                if accepted and question:
                    event_questions.append(question)
                    context['existing_questions'].append(question)
                history.append(decision)
                context['rejection_history'].append(history_item(decision))
            if len(admitted) >= self.cfg['generated_per_iteration']:
                break
        value = {'admitted':admitted, 'rejected':rejected, 'generated':len(admitted)+len(rejected),
                 'status':'partial' if stage_errors else 'completed', 'stage_errors':stage_errors,
                 'repair_attempts':sum(len(a['provenance']['review'].get('repair_history',[])) for a in admitted)
                     + sum(len(r.get('repair_history',[])) for r in rejected),
                 'repaired_admitted':sum(bool(a['provenance']['review'].get('repair_history')) for a in admitted)}
        if accepted:
            value.update(event_id=accepted['event_id'], train_before_sha256=dataset['sha256'],
                         questions=list(dict.fromkeys(event_questions)))
        save(finished, value)
        if not accepted:
            save(history_path, history)
        return value

    async def extend_train(self, dataset, version, batch, records, admitted, directory, meta):
        tasks = dataset['tasks'] + [a['task'] for a in admitted]
        references = {**dataset['references'], **{a['task']['instance_id']: a['reference'] for a in admitted}}
        provenance = {**dataset['provenance'], **{a['task']['instance_id']: a['provenance'] for a in admitted}}
        extended = snapshot(tasks, references, provenance)
        cached = {r['instance_id']: batch/r['instance_id'] for r in records}
        records, score = await self.batch(extended, version, directory, {**meta, 'phase':'train_extension'}, cached)
        return extended, directory, records, score

    async def train(self, split, replicate, arm):
        key = f"{split['seed']}:{replicate}:{arm}"
        root = self.root/f"split-{split['seed']}"/f'replicate-{replicate}'/arm
        root.mkdir(parents=True, exist_ok=True)
        meta = dict(split_seed=split['seed'], replicate_id=replicate, arm=arm, split_hash=split['sha256'])
        from sql_evolution.tracing import session_id
        token = session_id.set(f'{self.root.name}:{key}')
        try:
            self.state['arms'][key] = {'status':'training'}
            self.commit()
            version = self.base
            dataset = snapshot(split['train'])
            batch = root/'initial-train'
            records, score = await self.batch(dataset, version, batch, {**meta,'iteration':0,'phase':'initial_train'})
            cp_path = root/'checkpoints/0.json'
            if not cp_path.exists():
                training = totals(self.training_records(meta))
                checkpoint = dict(iteration=0, version=version, dataset=dataset, batch=str(batch), score=score,
                    training=training, iteration_cost=training, update_status='initial', optimizer_calls=0, applied=0, unchanged=0)
                save(cp_path, checkpoint)
                self.publish_ledger()
            optimizer_calls = applied = unchanged = 0
            last_optimizer_iteration = None
            for iteration in range(1,self.cfg['max_iterations']+1):
                path = root/'checkpoints'/f'{iteration}.json'
                if path.exists():
                    checkpoint = read(path)
                    version, dataset, batch = checkpoint['version'], checkpoint['dataset'], Path(checkpoint['batch'])
                    score = checkpoint['score']
                    records = [json.loads(x) for x in (batch/'evaluation.jsonl').read_text().splitlines()]
                    optimizer_calls, applied, unchanged = (checkpoint[k] for k in ('optimizer_calls','applied','unchanged'))
                    if (root/f'iteration-{iteration}'/'optimization.json').is_file():
                        last_optimizer_iteration = iteration
                    continue
                directory = root/f'iteration-{iteration}'
                directory.mkdir(exist_ok=True)
                status, reason = 'unchanged', 'no_failures'
                generation_source_iteration = None
                generation_timing = None
                admission = {'admitted':[], 'rejected':[], 'generated':0, 'stage_errors':[],
                             'status':'disabled_by_protocol' if arm == 'static' else 'skipped_no_failures'}
                optimizer_outcome = {'status':'skipped_no_failures'}
                round_meta = {**meta, 'iteration':iteration, 'dataset_version':dataset['sha256'],
                              'agent_version':version_hash(version)}
                if (arm == 'dynamic' and self.cfg.get('challenge_solved_train', False)
                        and last_optimizer_iteration is not None and score['correct'] == score['total']):
                    source = root/f'iteration-{last_optimizer_iteration}'
                    generation_source_iteration = last_optimizer_iteration
                    generation_timing = 'before_optimization'
                    context = {**read(source/'context.json'), 'solved_train': True}
                    admission = await self.generation(context, version, directory/'generation', round_meta,
                                                      dataset, iteration, source_round=source)
                    if admission['admitted']:
                        dataset, batch, records, score = await self.extend_train(
                            dataset, version, batch, records, admission['admitted'], directory/'extended-train', round_meta)
                before = records
                failures = [r for r in before if r['score']==0]
                synthetic_failures = {r['instance_id'] for r in failures if r['instance_id'] in dataset['references']}
                cited_failures = set()
                if failures:
                    context = build_context(batch)
                    round_meta['dataset_version'] = dataset['sha256']
                    save(directory/'context.json', context)
                    optimizer_outcome_path = directory/'optimizer-outcome.json'
                    if optimizer_outcome_path.exists():
                        optimizer_outcome = read(optimizer_outcome_path)
                        candidate = optimizer_outcome['candidate']
                        optimization = optimizer_outcome['optimization']
                    else:
                        try:
                            _, target = await self.execute('optimizer', 'Improve this solver; read cases as needed.\n'+json.dumps({'version':version,'cases':[{k:c[k] for k in ('instance_id','evaluation','provenance')} for c in context['cases']]}),
                                directory/'optimizer', metadata={**round_meta,'phase':'optimization'}, optimizer_context=context, langfuse=self.langfuse)
                            candidate = load_version(target/'candidate.json')
                            optimization = read(target/'optimization.json')
                            optimizer_outcome = {'status':'completed'}
                        except (RoleExecutionError,ValueError,KeyError) as exc:
                            if not self.resilient:
                                raise
                            optimizer_outcome = self.phase_failure('optimizer',exc,directory/'optimizer-failure.json')
                            candidate = version
                            if isinstance(exc,RoleExecutionError):
                                try:
                                    candidate = load_version(exc.artifact('candidate.json'))
                                except (ValueError,OSError,KeyError):
                                    pass
                            optimizer_outcome['status'] = 'partial_recovered' if candidate != version else 'failed_unchanged'
                            optimization = {'diagnosis':None,'expected_effect':None,
                                'evidence_ids':[r['instance_id'] for r in failures],
                                'evidence_origin':'harness_train_failure_ids; no model diagnosis available',
                                'completion_status':optimizer_outcome['status'], 'error':str(exc)}
                            if optimizer_outcome['status'] == 'partial_recovered':
                                finished = recovered_optimizer_finish(exc.directory, candidate,
                                                                      {r['instance_id'] for r in failures})
                                if finished is not None:
                                    optimization = finished
                        optimizer_outcome.update(candidate=candidate,optimization=optimization)
                        optimizer_outcome['creation_cost'] = totals([
                            r for r in self.training_records(meta)
                            if r.get('iteration') == iteration and r['role'] == 'optimizer'
                        ])
                        save(optimizer_outcome_path,optimizer_outcome)
                    save(directory/'optimization.json', optimization)
                    last_optimizer_iteration = iteration
                    recovered_finish = (optimizer_outcome['status'] == 'partial_recovered'
                                        and candidate != version
                                        and optimization.get('evidence_origin') == 'recovered_finish_optimization'
                                        and optimization.get('candidate_sha256') == version_hash(candidate))
                    if optimizer_outcome['status'] == 'completed' or recovered_finish:
                        cited_failures = synthetic_failures.intersection(optimization.get('evidence_ids', []))
                    (directory/'changes.diff').write_text(''.join(difflib.unified_diff(json.dumps(version,indent=2).splitlines(True),json.dumps(candidate,indent=2).splitlines(True))))
                    if candidate != version:
                        status = 'applied'
                        version = candidate
                        batch = directory/'validation'
                        records, score = await self.batch(dataset, version, batch, {**round_meta,'phase':'candidate_validation'})
                    reason = None if optimizer_outcome['status']=='completed' else optimizer_outcome['status']
                    if arm == 'dynamic' and generation_timing is None:
                        generation_source_iteration = iteration
                        generation_timing = 'after_optimization'
                        admission = await self.generation(context, version, directory/'generation',
                            {**round_meta, 'agent_version':version_hash(version)}, dataset, iteration)
                comparison = compare_evaluations(before, records)
                old_accuracy = sum(r['score'] for r in before)/len(before)
                same_accuracy = sum(r['score'] for r in records)/len(records)
                if admission['admitted'] and generation_timing == 'after_optimization':
                    dataset, batch, records, score = await self.extend_train(
                        dataset, version, batch, records, admission['admitted'], directory/'extended-train', round_meta)
                # Measure first exposure with the pre-edit answer when generation preceded optimization.
                extension_records = before if generation_timing == 'before_optimization' else records
                admitted_ids = {a['task']['instance_id'] for a in admission['admitted']}
                new_failures = sorted(r['instance_id'] for r in extension_records
                                      if r['instance_id'] in admitted_ids and r['score'] == 0)
                persist_snapshot(self.root/'datasets', dataset)
                training = self.training_records(meta)
                optimizer_calls = sum(r['role'] == 'optimizer' for r in training)
                applied += status=='applied'
                unchanged += status=='unchanged'
                checkpoint = dict(iteration=iteration, version=version, agent_hash=version_hash(version), dataset=dataset,
                    batch=str(batch), score=score, update_status=status, reason=reason,
                    comparison=comparison, delta_accuracy=same_accuracy-old_accuracy,
                    generation_source_iteration=generation_source_iteration, generation_timing=generation_timing,
                    newly_failed_synthetic_ids=new_failures, optimizer_input_synthetic_failure_ids=sorted(synthetic_failures),
                    optimizer_cited_synthetic_failure_ids=sorted(cited_failures),
                    applied_with_synthetic_evidence=(status == 'applied' and bool(cited_failures)),
                    optimizer_status=optimizer_outcome['status'], generation_status=admission.get('status','completed'),
                    phase_failures=[{k:v for k,v in optimizer_outcome.items() if k not in ('candidate','optimization')}]
                        if optimizer_outcome.get('error') else [],
                    generation_errors=admission.get('stage_errors',[]),
                    candidate_repairs=admission.get('repair_attempts',0), repaired_admitted=admission.get('repaired_admitted',0),
                    generated=admission['generated'], admitted=len(admission['admitted']), rejected=len(admission['rejected']),
                    training=totals(training), iteration_cost=totals([r for r in training if r.get('iteration') == iteration]),
                    optimizer_calls=optimizer_calls, applied=applied, unchanged=unchanged)
                save(path, checkpoint)
                self.publish_ledger()
                from sql_evolution.tracing import enqueue_event
                event={k:v for k,v in checkpoint.items() if k not in ('version','dataset')}
                event['agent_hash']=version_hash(version)
                event['dataset_hash']=dataset['sha256']
                if self.cfg['logging_mode']=='content' and (directory/'changes.diff').exists():
                    changes=(directory/'changes.diff').read_text()
                    event['diff_excerpt']=changes[:8000]
                    event['diff_excerpt_truncated']=len(changes)>8000
                enqueue_event(self.root, f'{key}:{iteration}', 'iteration-summary', {**meta,'iteration':iteration,'agent_version':version_hash(version),'dataset_version':dataset['sha256']}, event)
                print(f'{key} iteration {iteration}/{self.cfg["max_iterations"]}: {status}, train={score["accuracy"]}, size={len(dataset["tasks"])}',flush=True)
            self.state['arms'][key] = {'status':'trained','final_checkpoint':str(path)}
            self.commit()
        except BaseException as exc:
            self.state['arms'][key] = {'status':'error','error':str(exc) or type(exc).__name__}
            self.commit()
            raise
        finally:
            session_id.reset(token)

    async def train_until_complete(self,split,replicate,arm):
        while True:
            try:
                return await self.train(split,replicate,arm)
            except Exception as exc:
                if not self.resilient:
                    raise
                await self.recovery_wait(exc,{'split_seed':split['seed'],'replicate_id':replicate,
                    'arm':arm,'phase':'arm_recovery'},self.root/f"split-{split['seed']}"/f'replicate-{replicate}'/arm)
                key = f"{split['seed']}:{replicate}:{arm}"
                self.state['arms'][key]['status'] = 'waiting_retry'
                self.commit()

    async def run(self, service_url=None):
        if fingerprint(self.data_dir) != resume_fingerprint(self.root, self.manifest):
            raise ValueError('Code, runtime, locks or data changed since experiment creation')
        if self.cfg['arms'] == GEPA_ARMS:
            from sql_evolution.gepa_experiment import run_comparison
            return await run_comparison(self, service_url)
        try:
            return await self.run_fixed_horizon(service_url)
        finally:
            self.publish_ledger()

    async def run_fixed_horizon(self, service_url):
        splits = read(self.root/'split.json')
        settings_path = self.root/'execution-settings.json'
        settings = read(settings_path) if settings_path.exists() else []
        settings.append({'started_at':time.time(), 'workers':self.workers,
                         'candidate_repair_attempts':self.cfg.get('candidate_repair_attempts',2),
                         'failure_policy':self.cfg.get('failure_policy','continue'),
                         'recovery_wait_seconds':self.cfg.get('recovery_wait_seconds',30.0),
                         'rate_limit_max_attempts':self.cfg.get('rate_limit_max_attempts',10),
                         'rate_limit_wait_seconds':self.cfg.get('rate_limit_wait_seconds',30.0),
                         'rate_limit_max_wait_seconds':self.cfg.get('rate_limit_max_wait_seconds',300.0)})
        save(settings_path,settings)
        print(f"Workers: static={self.workers['static']}, dynamic={self.workers['dynamic']}",flush=True)
        self.state['status'] = 'training'
        self.state.pop('error',None)
        self.state.pop('errors',None)
        self.commit()
        async with sql_service(self.data_dir, service_url, log_path=self.root/'sql-service.log') as self.url:
            errors = []
            for split in splits:
                for replicate in range(self.cfg['replicates']):
                    pending = [arm for arm in self.cfg['arms'] if self.state['arms'].get(
                        f"{split['seed']}:{replicate}:{arm}", {}).get('status') != 'trained']
                    outcomes = await asyncio.gather(*(self.train_until_complete(split,replicate,arm) for arm in pending),
                                                    return_exceptions=True)
                    for outcome in outcomes:
                        if isinstance(outcome, BaseException):
                            if not isinstance(outcome, Exception):
                                raise outcome
                            errors.append(str(outcome))
            if errors:
                self.state.update(status='interrupted', errors=errors)
                self.commit()
                raise RuntimeError('Training interrupted: '+'; '.join(errors))
            # Durable barrier: every planned arm is trained before first holdout call.
            self.state.update(training_frozen=True,status='holdout')
            self.commit()
            for split in splits:
                holdout = snapshot(split['holdout'])
                for replicate in range(self.cfg['replicates']):
                    async def evaluate_arm(arm):
                        root=self.root/f"split-{split['seed']}"/f'replicate-{replicate}'/arm
                        for iteration in self.cfg['checkpoint_iterations']:
                            target=root/'holdout'/f'{iteration}.json'
                            if target.exists() and read(target)['score']['valid']:
                                continue
                            cp=read(root/'checkpoints'/f'{iteration}.json')
                            meta=dict(split_seed=split['seed'],replicate_id=replicate,arm=arm,iteration=iteration,
                                checkpoint_iteration=iteration,phase='checkpoint_holdout',split_hash=split['sha256'])
                            records,score=await self.batch(holdout,cp['version'],root/'holdout'/f'batch-{iteration}',meta)
                            cost=totals([r for r in self.ledger().values() if all(r.get(k)==v for k,v in meta.items())])
                            save(target,dict(**meta,agent_hash=version_hash(cp['version']),score=score,records=records,
                                training=cp['training'],holdout_cost=cost))
                            self.publish_ledger()
                    outcomes = await asyncio.gather(*(evaluate_arm(arm) for arm in self.cfg['arms']),
                                                    return_exceptions=True)
                    for outcome in outcomes:
                        if isinstance(outcome, BaseException):
                            raise outcome
            from sql_evolution.reporting import report
            result=report(self.root)
            from sql_evolution.tracing import enqueue_event
            enqueue_event(self.root, 'comparison-final', 'comparison-summary', {'experiment_id':self.root.name},result)
            self.state['status']='complete'
            self.commit()
            return result


async def launch(args):
    if args.upgrade_runner and not args.resume:
        raise ValueError('--upgrade-runner requires --resume')
    s3_sync = bool(getattr(args, 's3_sync', False))
    s3_sync_interval = getattr(args, 's3_sync_interval', 300.0)
    if args.resume:
        directory=args.resume.resolve()
        if s3_sync:
            from sql_evolution.s3 import pull_if_missing
            pull_if_missing(directory)
        if args.config and configuration(args.config) != read(directory/'config.json'):
            raise ValueError('Resume configuration differs')
    else:
        source = args.config or ROOT/'configs/comparison.toml'
        cfg=configuration(source)
        directory=(args.output_dir or ROOT/'runs'/('comparison-'+uuid4().hex[:12])).resolve()
        data_dir = Path(cfg.get('data_dir', DEFAULT_DATA))
        if 'dataset_percentages' in cfg:
            prepare_sizes(directory, cfg, data_dir, source)
        else:
            prepare(directory, cfg, data_dir, config_source=source)
    cfg = read(directory/'config.json')
    from sql_evolution.s3 import periodic_s3_sync
    async with periodic_s3_sync(directory, enabled=s3_sync and not args.dry_run, interval=s3_sync_interval):
        if 'dataset_percentages' in cfg:
            await run_sizes(directory, cfg, args)
        else:
            await run_prepared(directory, args)


def size_directory(directory, percent):
    return directory / f'{directory.name}-{percent}pct'


def prepare_sizes(directory, cfg, data_dir, source):
    if directory.exists():
        raise FileExistsError(f'Run directory already exists: {directory}')
    directory.parent.mkdir(parents=True, exist_ok=True)
    inputs = prepare_inputs(data_dir)
    base = {k: v for k, v in cfg.items() if k != 'dataset_percentages'}
    # Publish the grid only after every independently resumable run is ready.
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        staged = Path(tmp)/directory.name
        for percent in cfg['dataset_percentages']:
            prepare(size_directory(staged, percent), {**base, 'dataset_percent': percent},
                    data_dir, config_source=source, inputs=inputs)
        save(staged/'config.json', cfg)
        staged.rename(directory)


async def run_traced_size(child, args):
    # The SDK caches its span exporter by public key for the process lifetime.
    command = [sys.executable, '-m', 'sql_evolution.experiment', '--resume', str(child), '--langfuse']
    if args.upgrade_runner:
        command.append('--upgrade-runner')
    for flag in ('static_workers', 'dynamic_workers', 'service_url'):
        value = getattr(args, flag)
        if value is not None:
            command.extend(['--' + flag.replace('_', '-'), str(value)])
    process = await asyncio.create_subprocess_exec(*command)
    try:
        status = await process.wait()
    except asyncio.CancelledError:
        if process.returncode is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
            await process.wait()
        raise
    if status:
        raise RuntimeError(f'Trainer for {child.name} exited with status {status}')


@contextmanager
def runner_lock(directory):
    with (directory/'runner.lock').open('a') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another runner owns this experiment')
        yield


async def run_sizes(directory, cfg, args):
    rows = []
    with runner_lock(directory):
        for percent in cfg['dataset_percentages']:
            child = size_directory(directory, percent)
            child_cfg = read(child/'config.json')
            expected = {k: v for k, v in cfg.items() if k != 'dataset_percentages'}
            if child_cfg != {**expected, 'dataset_percent': percent}:
                raise ValueError(f'Size configuration differs: {child}')
            if args.dry_run:
                await run_prepared(child, args)
                continue
            if read(child/'state.json')['status'] != 'complete':
                if args.langfuse:
                    await run_traced_size(child, args)
                else:
                    await run_prepared(child, args)
            with runner_lock(child):
                row = size_result(child, percent, cfg)
            rows.append(row)
            save(directory/'size-comparison.json', rows)


def size_result(child, percent, cfg):
    gepa = cfg['arms'] == GEPA_ARMS
    report_name = 'summary.json' if gepa else 'comparison.json'
    result = read(child/report_name)
    splits = read(child/'split.json')
    row = dict(dataset_percent=percent, report=str((child/report_name).relative_to(child.parent)),
               initial_train_sizes={s['seed']: len(s['train_initial' if gepa else 'train']) for s in splits})
    from sql_evolution.reporting import audit_counts
    changed = False
    for field, filename in (('manual_semantic_audit', 'semantic-audit.csv'),
                            ('manual_rejection_audit', 'semantic-rejection-audit.csv')):
        if field in result:
            counts = {**result[field], **audit_counts(child/filename)}
            changed |= counts != result[field]
            result[field] = row[field] = counts
    if changed:
        save(child/report_name, result)
    if gepa:
        row.update({k: result[k] for k in ('primary_pairs_complete',
                   'primary_delta_accuracy', 'stability_rates') if k in result})
        plans = {p['run_id']: p for p in read(child/'manifest.json')['planned_runs']}
        paired_rounds = {(p['split_seed'], p['replicate_id']): p['primary'].get('iteration')
                         for p in result.get('pairs', [])}
        row['arms'] = []
        for arm in result['arms']:
            plan = plans[arm['run_id']]
            iteration = paired_rounds.get((plan['split_seed'], plan['replicate_id']))
            point = arm['points'][-1 if iteration is None else iteration]
            row['arms'].append({**plan, 'candidate_id': point['candidate_id'], 'iteration': point.get('iteration'),
                                'holdout_accuracy': point.get('score', {}).get('accuracy'),
                                'completed_rounds': arm['completed_rounds'],
                                'training_cost_usd': arm['training']['cost_usd']})
    else:
        row['arms'] = result['finals']
        row['aggregate'] = result['aggregate']
    return row


async def run_prepared(directory, args):
    with runner_lock(directory):
        if args.upgrade_runner:
            upgrade_runner(directory)
        print(f'Experiment: {directory}', flush=True)
        if args.resume:
            print('Resuming saved tasks and checkpoints; completed evaluations are reused.', flush=True)
        if args.dry_run:
            print(json.dumps({'run_dir':str(directory),'status':'prepared','config':read(directory/'config.json')},indent=2))
            return
        if not os.environ.get('OPENROUTER_API_KEY'):
            raise ValueError('Set OPENROUTER_API_KEY')
        for path in ('node_modules/node/bin/node','node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js'):
            if not (ROOT/path).exists():
                raise RuntimeError('Run npm ci before starting experiment')
        from sql_evolution.tracing import tracing_client, shared_client, logging_content
        from sql_evolution.telemetry import start_sender
        with tracing_client(enabled=args.langfuse,spool_dir=directory/'span-outbox') as client:
            if client is not None:
                start_sender(directory)
            token=shared_client.set(client)
            content=logging_content.set(read(directory/'config.json')['logging_mode']=='content')
            try:
                print(json.dumps(await Experiment(directory,langfuse=args.langfuse,
                    static_workers=args.static_workers,dynamic_workers=args.dynamic_workers).run(args.service_url),indent=2))
            except BaseException as exc:
                state=read(directory/'state.json')
                state.update(status='interrupted', error=str(exc) or type(exc).__name__)
                save(directory/'state.json',state)
                raise
            finally:
                # Context exit only flushes traces to the LOCAL spool. No network join here.
                logging_content.reset(content)
                shared_client.reset(token)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--upgrade-runner', action='store_true',
                        help='Audit runner, reporting and role completion/recovery changes on resume')
    parser.add_argument('--static-workers',type=int,help='Override static task workers (default: config or 4)')
    parser.add_argument('--dynamic-workers',type=int,help='Override dynamic task workers (default: config or 4)')
    parser.add_argument('--service-url')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--langfuse',action='store_true')
    parser.add_argument('--s3-sync',action='store_true',
                        help='Auto-pull missing resume runs from S3 and periodically push progress to S3')
    parser.add_argument('--s3-sync-interval',type=float,default=300.0,
                        help='Seconds between periodic S3 uploads when --s3-sync is enabled (default: 300)')
    args=parser.parse_args()
    try:
        asyncio.run(launch(args))
    except (ValueError,RuntimeError,OSError,TimeoutError,sqlite3.Error) as exc:
        parser.exit(1,f'Error: {exc}\n')


if __name__=='__main__':
    main()
