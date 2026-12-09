"""Read-only inference utilities shared by Evaluation and Policy Visualization."""
import hashlib
from pathlib import Path
import sys

from configuration import CODE, SIM, relocated_experiment_path, simulator_settings, upgrade_legacy_physics


def prepare_snapshot(run, cfg):
    """Restore the session-specific source and relocate machine-dependent paths."""
    reward = Path(cfg['reward_module_path'])
    source = (run.joinpath(*reward.parts[reward.parts.index('sessions'):-1])
              if 'sessions' in reward.parts else run/'source')
    if not (source/'reward.py').is_file():
        raise FileNotFoundError(f'Missing saved reward: {source}')
    cfg['reward_module_path'] = str(source/'reward.py')
    sys.path.insert(0, str(source))
    # Keep the saved policy/observation modules and use the current NAO physics.
    sys.path.insert(0, str(SIM))
    settings = cfg['isaac']
    runtime = simulator_settings()
    settings.update(upgrade_legacy_physics(settings, runtime))
    for key in ('isaac_lab_path', 'isaac_sim_path', 'isaac_python'):
        settings[key] = runtime[key]
    for key in ('asset', 'urdf_source', 'standing_ground'):
        if settings.get(key):
            settings[key] = str(relocated_experiment_path(settings[key], CODE))
    asset = Path(settings['asset'])
    if hashlib.sha256(asset.read_bytes()).hexdigest() != settings['asset_sha256']:
        raise ValueError('Inference asset differs from the training snapshot')
    return asset


def deterministic_policy(config, spec, weights):
    import torch
    from basewalk.sac import SquashedGaussianActor
    actor = SquashedGaussianActor(config, spec).eval()
    actor.load_state_dict(weights, strict=True)

    @torch.inference_mode()
    def act(obs):
        return actor(torch.as_tensor(obs, dtype=torch.float32)[None])[0].numpy()
    return act


def inference_environment(settings, cfg, asset, folder, environment_type=None):
    import isaaclab.sim as sim_utils
    from environment import IsaacTurn
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
        dt=settings['physics_dt'], device=settings['device'], render_interval=settings['decimation']))
    return (environment_type or IsaacTurn)(sim, settings, cfg, asset, folder/'usd')
