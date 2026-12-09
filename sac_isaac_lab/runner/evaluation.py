"""Deterministic planar walking evaluation for saved Isaac SAC runs."""
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from configuration import CODE, read_json
from saved_policy import deterministic_policy, inference_environment, prepare_snapshot


def command_bank(spec, seed, count):
    rng = random.Random(seed)
    bounds = [spec[key] for key in ('vx_range_m_s', 'vy_range_m_s')]
    for low, high in bounds:
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError('Each velocity range needs finite, increasing bounds')
    return [[rng.uniform(*bounds[0]), rng.uniform(*bounds[1]), 0.] for _ in range(count)]


def candidates(run, end):
    import torch
    folder = run / 'checkpoints'
    files = sorted(folder.glob('step_*.pth'))
    files.extend(folder / name for name in ('latest.pth', 'recovery_latest.pth'))
    found = {}
    for path in files:
        if not path.is_file():
            continue
        named_step = int(path.stem[5:]) if path.stem.startswith('step_') else None
        if named_step is not None and not end - 10000 < named_step <= end:
            continue
        payload = torch.load(path, map_location='cpu', weights_only=False)
        step = payload['env_steps']
        if named_step is not None and step != named_step:
            raise ValueError(f'Checkpoint step mismatch in {path}')
        if end - 10000 < step <= end:
            digest = hashlib.sha256()
            for name, tensor in sorted(payload['actor'].items()):
                digest.update(name.encode())
                digest.update(tensor.contiguous().numpy().tobytes())
            key = step, digest.hexdigest()
            if key not in found:
                found[key] = dict(checkpoint=path.name, step=step, actor_sha256=key[1],
                                  actor=payload['actor'], config=payload['config'], sac_spec=payload['sac_spec'])
    return list(found.values())


def trial(env, policy, command, steps, warmup):
    import numpy as np
    obs = env.reset(command)
    velocities = []
    for i in range(1, steps + 1):
        if not np.isfinite(obs).all():
            raise ValueError('Non-finite evaluation observation')
        action = policy(obs)
        if not np.isfinite(action).all():
            raise ValueError('Non-finite evaluation action')
        obs, _, fell, truncated, info = env.step(action)
        if not np.isfinite(info['actual_velocity']).all() or not np.isfinite(obs).all():
            raise ValueError('Non-finite evaluation feedback')
        if fell or (truncated and i < steps):
            return dict(command=command, status='fell' if fell else 'truncated', steps=i)
        if i > warmup:
            velocities.append(info['actual_velocity'][:2].copy())
    vx, vy = map(float, np.mean(velocities, axis=0, dtype=np.float64))
    return dict(command=command, status='completed', steps=steps, mean_vx=vx, mean_vy=vy,
                error_m_s=math.hypot(vx-command[0], vy-command[1]))


def assess(env, candidate, commands, steps, warmup):
    policy = deterministic_policy(candidate['config'], candidate['sac_spec'], candidate['actor'])
    trials = [trial(env, policy, cmd, steps, warmup) for cmd in commands]
    errors = [row['error_m_s'] for row in trials if row['status'] == 'completed']
    return dict(checkpoint=candidate['checkpoint'], step=candidate['step'],
                actor_sha256=candidate['actor_sha256'], completed=len(errors), trials=trials,
                mean_error_m_s=sum(errors)/len(errors) if errors else None)


def rank(result):
    error = result['mean_error_m_s']
    return (-result['completed'], error if error is not None else math.inf,
            -result['step'], result['checkpoint'])


def compare(env, pool, report):
    screening = report['screening']
    if len(pool) > 10:
        for candidate in pool:
            screening.append(assess(env, candidate, report['screen_commands'], 100, 25))
        shortlisted = {r['checkpoint'] for r in sorted(screening, key=rank)[:10]}
        pool = [c for c in pool if c['checkpoint'] in shortlisted]
    results = report['results']
    for candidate in pool:
        results.append(assess(env, candidate, report['commands'], 200, 50))
    results.sort(key=rank)
    if results and results[0]['completed'] == len(report['commands']):
        name = results[0]['checkpoint']
        return next(c for c in pool if c['checkpoint'] == name)


def write_report(folder, report, winner):
    import torch
    report['winner'] = winner['checkpoint'] if winner else None
    if winner:
        torch.save(dict(kind='isaac_sac_eval_actor_v1', **winner), folder/'best_actor.pth')
    (folder/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    lines = ['# Planar walking evaluation', '', f"Run: {folder.parent.parent.name}",
             f"Final logged step: {report['end_step']}", f"Eligible checkpoints: {report['candidate_count']}",
             '', f"Best Actor: {report['winner'] or 'No qualifying Actor'}", '',
             'Each command starts from reset. Ranking uses mean planar tracking error over ten commands.',
             'Only Actors completing all ten commands qualify. Lower error is better.', '',
             '| Checkpoint | Completed | Mean error on completed commands (m/s) |',
             '|---|---:|---:|']
    for row in report['results']:
        error = row['mean_error_m_s']
        display = 'N/A' if error is None else f'{error:.6f}'
        lines.append(f"| {row['checkpoint']} | {row['completed']}/10 | {display} |")
    lines.extend(['', 'See results.json for commands, per-axis velocities, falls and screening results.'])
    (folder/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def evaluate_run(args, run, folder, spec):
    with (run/'training.csv').open(encoding='utf-8-sig', newline='') as stream:
        end = max(int(row['step']) for row in csv.DictReader(stream))
    pool = candidates(run, end)
    report = dict(end_step=end, candidate_count=len(pool), config=spec,
                  commands=command_bank(spec, spec['seed'], 10),
                  screen_commands=command_bank(spec, spec['seed'] + 1, 3),
                  screening=[], results=[])
    if not pool:
        write_report(folder, report, None)
        return
    cfg = read_json(run/'effective_config.json')
    settings = cfg['isaac']
    asset = prepare_snapshot(run, cfg)
    args.device = args.device or settings['device']
    args.headless = True
    settings.update(num_envs=1, headless=True, device=args.device)
    from runtime_versions import kit_arguments, project_experience, require_versions
    report['runtime'] = require_versions(settings)
    args.kit_args = (args.kit_args + ' ' + kit_arguments(settings, CODE)).strip()
    args.experience = project_experience(args, settings, folder)
    from isaaclab.app import AppLauncher
    app = AppLauncher(args).app
    try:
        env = inference_environment(settings, cfg, asset, folder)
        winner = compare(env, pool, report)
        write_report(folder, report, winner)
    finally:
        # Match the training launcher: a stalled Kit shutdown must release this worker.
        exit_code = int(sys.exc_info()[0] is not None)
        timeout = threading.Timer(15., os._exit, args=(exit_code,))
        timeout.daemon = True
        timeout.start()
        try:
            app.close(wait_for_replicator=False)
        finally:
            timeout.cancel()


def launch_evaluation(args):
    spec = read_json(CODE/'eval_config.json')
    paths = spec['runs']
    if not isinstance(paths, list) or not paths:
        raise ValueError('Set runs in sac_isaac_lab/eval_config.json to the run directories to evaluate')
    runs = [(CODE / path).resolve(strict=True) for path in paths]
    if len(set(runs)) != len(runs):
        raise ValueError('Duplicate evaluation run')
    for run in runs:
        if not (run/'effective_config.json').is_file() or not (run/'training.csv').is_file():
            raise ValueError(f'Expected a training run directory: {run}')
    if args.eval_run is None:
        failures = []
        for run in runs:
            proc = subprocess.run([sys.executable, *sys.argv, '--eval-run', str(run)])
            if proc.returncode:
                failures.append(str(run))
        if failures:
            raise RuntimeError('Evaluation failed for ' + ', '.join(failures))
        return
    run = args.eval_run.resolve(strict=True)
    if run not in runs:
        raise ValueError('Evaluation run is absent from eval_config.json')
    batch = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid4().hex[:8]
    folder = run/'evaluation'/batch
    folder.mkdir(parents=True)
    print('Evaluation output:', folder, flush=True)
    try:
        evaluate_run(args, run, folder, spec)
    except Exception as exc:
        (folder/'error.txt').write_text(str(exc), encoding='utf-8')
        raise
