"""Interactive deterministic playback for one saved NAO walking policy."""
import math
from functools import partial
from pathlib import Path
from uuid import uuid4

import numpy as np

from configuration import CODE, experiment_directory, read_json
from run_storage import continue_checkpoint, selected_checkpoint
from saved_policy import deterministic_policy, inference_environment, prepare_snapshot


def select_model(spec):
    experiment = spec['experiment']
    # The original numbered experiments stored runs directly under the module.
    folder = CODE if experiment in ('001', '002', '003') else experiment_directory(experiment)
    root = folder/'runs'
    name = spec['run']
    if name == 'latest':
        name = (root/'latest_run.txt').read_text(encoding='utf-8-sig').strip()
    run = (root/name).resolve(strict=True)
    if not run.is_relative_to(root.resolve()) or not (run/'effective_config.json').is_file():
        raise ValueError(f'Expected a saved training run under {root}: {run}')
    key = spec['checkpoint']
    if key == 'best_or_latest':
        winners = sorted(run.glob('evaluation/*/best_actor.pth'))
        if winners:
            return run, winners[-1]
        key = 'latest.pth'
    if key == 'latest.pth':
        latest = continue_checkpoint(root, dict(run=run.relative_to(root).as_posix(), checkpoint=key))
        return run, selected_checkpoint(run, latest, follow_latest=True)
    path = Path(key)
    if not path.is_absolute():
        path = (run/'checkpoints' if path.parent == Path('.') else run)/path
    return run, path.resolve(strict=True)


def validate(spec, limits):
    if type(spec['num_envs']) is not int or spec['num_envs'] != 1:
        raise ValueError('Interactive playback uses the single-robot Evaluation environment (num_envs = 1)')
    for value in [spec['headless'], *(spec['display'][k] for k in
            ('axes','angle_scale','distance_scale','start_marker','trajectory','heading','velocity_arrows','telemetry'))]:
        if type(value) is not bool:
            raise ValueError('Headless and display toggles must be JSON booleans')
    spacing = spec['display']['ring_spacing_m']
    if not .01 <= spacing <= 2.:
        raise ValueError('ring_spacing_m must be between 0.01 and 2 m')
    command = [spec['initial_command'][key] for key in ('vx','vy','yaw_rate')]
    if any(type(v) not in (int, float) or not lo <= v <= hi for v, (lo, hi) in zip(command, limits)):
        raise ValueError(f'initial_command must be within the saved command ranges: {limits}')
    return command


def playback(app, env, policy, command, panel, overlay):
    initial = np.asarray(command, dtype=np.float32)
    step = 0
    status = 'Running'
    needs_reset = True
    while app.is_running() and not (panel and panel.quit_requested):
        if not env.sim.is_playing():
            app.update()
            continue
        target = np.asarray(panel.command(), dtype=np.float32) if panel else initial
        if needs_reset or (panel and panel.reset_requested):
            if panel:
                panel.reset_requested = False
            obs = env.reset(target)
            origin = env.pos[:2].copy()
            world = np.zeros(2)
            step, status, needs_reset = 0, 'Running', False
            if overlay:
                overlay.reset(env.pos)
            print(f'Visualization reset: initial XY {origin.tolist()}', flush=True)
        elif status == 'Running':
            if not np.array_equal(target, env.command):
                env.command = target
                obs = env._obs()
            if not np.isfinite(obs).all():
                raise FloatingPointError('Nonfinite visualization observation')
            action = policy(obs)
            if not np.isfinite(action).all():
                raise FloatingPointError('Nonfinite visualization action')
            previous = env.pos[:2].copy()
            obs, _, fell, truncated, _ = env.step(action)
            world = (env.pos[:2]-previous)/env.dt
            step += 1
            status = 'Fallen' if fell else 'Time limit' if truncated else 'Running'
            if step == 1 or status != 'Running':
                print(f'Visualization step {step}: {status}, body velocity {env.velocity.tolist()}', flush=True)
        if overlay:
            overlay.update(env.pos, env.yaw, env.command, world)
        if panel:
            panel.update(step, status, env.yaw, math.dist(origin, env.pos[:2]), env.command, env.velocity, world)
            env.sim.render()
        elif status != 'Running':
            break


def launch_visualization(args):
    import torch
    from runtime_versions import kit_arguments, project_experience, require_versions
    from isaaclab.app import AppLauncher
    spec = read_json(CODE/'visualization_config.json')
    run, path = select_model(spec)
    payload = torch.load(path, map_location='cpu', weights_only=True)
    cfg = payload.get('config') or read_json(run/'effective_config.json')
    limits = cfg['environment']['command_ranges']
    command = validate(spec, limits)
    settings = cfg['isaac']
    if settings.get('experiment_variant', settings['experiment_id']) != spec['experiment']:
        raise ValueError(f'Checkpoint belongs to a different experiment: {path}')
    asset = prepare_snapshot(run, cfg)
    if not args.scene_only:
        policy = deterministic_policy(cfg, payload.get('sac_spec', cfg['sac']), payload.get('actor', payload))
    step = payload.get('env_steps', payload.get('step', 'unknown'))
    del payload
    args.headless = args.headless or spec['headless']
    if args.scene_only and args.headless:
        raise ValueError('The static scene check requires the visualization GUI')
    args.device = args.device or settings['device']
    settings.update(headless=args.headless, device=args.device, num_envs=1)
    require_versions(settings)
    folder = CODE/'runtime'/'visualization'/uuid4().hex[:12]
    folder.mkdir(parents=True)
    args.kit_args = (args.kit_args + ' ' + kit_arguments(settings, CODE,
                     state_root=CODE/'runtime/kit_state')).strip()
    args.experience = project_experience(args, settings, folder)
    def scene_progress(message):
        with (folder/'scene_check.log').open('a', encoding='utf-8') as log:
            print(message, file=log)
        print(message, flush=True)

    if args.scene_only:
        scene_progress(f'Starting Isaac Lab GUI for {asset}')
    print(f'Visualization checkpoint: {path} (step {step})', flush=True)
    app = AppLauncher(args).app
    try:
        # Use the shared simulator with saved settings and the archived Actor/observation code.
        from environment import IsaacTurn

        class PlaybackEnvironment(IsaacTurn):
            @staticmethod
            def score_motion(*args):
                # Walk-only rewards reject yaw and stand commands. Playback needs only feedback.
                return 0., {}

        # The viewer supplies the overlay and draws completed resets and control steps.
        # Keep individual PhysX substeps free of viewport updates.
        if args.scene_only:
            scene_progress('Isaac Lab GUI initialized; creating NAO and ground')
        panel = overlay = None
        camera = dict(eye=(1.25, -1.65, 1.65), target=(0., 0., .12))
        environment_factory = PlaybackEnvironment
        if not args.headless and not args.scene_only:
            def refresh_ground(sim):
                nonlocal overlay
                from visualization_scene import SceneOverlay
                scene_progress('Ground and light ready; starting viewport warmup')
                for frame in range(1, 121):
                    if not app.is_running():
                        raise SystemExit(0)
                    app.update()
                    if frame == 1:
                        scene_progress('First ground update returned')
                scene_progress('Completed 120 ground updates; adding the policy map')
                overlay = SceneOverlay(sim.stage, folder, spec['display'])
                overlay.reset((0., 0.))
                scene_progress('Policy map ready; creating NAO for Actor playback')

            environment_factory = partial(PlaybackEnvironment, on_ground_ready=refresh_ground)
        env = inference_environment(dict(settings, headless=True), cfg, asset, folder, environment_factory)
        if args.scene_only:
            env.sim.set_camera_view(**camera)
            scene_progress('NAO initialized; starting static viewport refresh')
            frame = 0
            while app.is_running():
                env.sim.render()
                frame += 1
                if frame in (1, 120, 600):
                    scene_progress(f'Completed {frame} viewport refreshes')
            return
        if overlay is not None:
            from visualization_panel import ControlPanel
            scene_progress('NAO initialized; setting playback camera and docking controls')
            env.sim.set_camera_view(**camera)
            overlay.create_motion_curves(env.sim.stage)
            panel = ControlPanel(command, limits, spec['display']['telemetry'], f'{path.name}   |   step {step}')
        playback(app, env, policy, command, panel, overlay)
    finally:
        app.close(wait_for_replicator=False)
