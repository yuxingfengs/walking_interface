# SAC-Isaac Lab

## Leg position control in the Isaac walking experiments

Fresh walking configurations select the Webots V5 leg motor profile. Every 20 ms the controller multiplies the position error by 10 s⁻¹ and clips the target velocity to 80% of the joint model's maximum speed. A torque-limited PhysX velocity drive holds that target over five 4 ms physics steps. The Actor supplies angles every 40 ms. Reset clears the selected robot's held velocity and restarts its servo clock.

The walking.webots_005 section mirrors the saved 005 scene. It disables self-collision, replaces ankle collision shapes with mirrored sole boxes, and uses the last contact sample at the Actor boundary. The IMU estimator supplies gravity, angular rates and planar speed to the walking Actor. PhysX uses smaller internal time steps because the 20 ms integration test failed stationary IMU calibration. The imported URDF, solver and contact impulses remain simulator-specific.

HipPitch, KneePitch and AnklePitch have 9.8 N·m torque limits. HipYawPitch, HipRoll and AnkleRoll have 14.8 N·m limits. The Webots 005 scene uses two driven HipYawPitch joints with the same target. Other profiles retain the URDF mimic constraint. Older position-PD snapshots carry their original servo profile. See the [walking actuator settings](../environments/isaac_lab/setup/simulator_config.json) and [V6 hardware measurements](../docs/NAO_V6_HARDWARE_TESTS.md).

### Walking policy velocity feedback

New walk_forward_random_vx training runs use PhysX torso-frame velocity, gravity
and angular rates, including their startup check. The standalone sensor check
retains `environment.planar_velocity_estimator`. A torso-mounted Isaac Lab IMU
samples specific force and angular rate every 4 ms. Five successive readings are
averaged independently for each robot every 20 ms. The estimator
calibrates on the last 0.5 s of each robot's standing reset, integrates each IMU
sample and corrects velocity with leg encoder kinematics and the normal load on
each foot every 40 ms. The Actor's planar velocity is expressed in the torso frame.
Reward, trajectory reports and termination continue to use their existing PhysX
measurements. Saved configurations without this estimator keep their original inputs.

## Run the saved SAC Actor on the Berlin United Webots NaoServer

Download the [Berlin United Webots project](https://scm.cms.hu-berlin.de/berlinunited/tools/naoth-webots), open its `worlds/nao_robocup_single_Lola2020_01.wbt` and start the simulation. The world uses the `NaoServer` controller. Its Python interpreter must have `msgpack` installed. Webots can select the interpreter through the controller's `runtime.ini` (see its `runtime-template.ini`). In this walking repository, run `git lfs pull` to download the checkpoint weights before starting the Actor.

From the project root, run the client in a Python environment with PyTorch and NumPy:

```powershell
& "$env:USERPROFILE\anaconda3\envs\webot\python.exe" .\sac_isaac_lab\runner\naoserver_actor.py --command 0.07756587 0 0 --seconds 5
```

The client defaults to port 1412 and the local `walk_lateral/runs/config_160698eeda46051d/train_20261210T105808Z_0dad3c65` run. Each launch selects its highest saved checkpoint step. On a different machine, pass `--run` to select an available run. Use `--run` and `--checkpoint` for another checkpoint with the same observation contract. Reload the world between trials to restore the initial pose. The client sends the saved standing pose during settling and calibrates the accelerometer and gyro over the final half second. It integrates every simulation tick, corrects the accelerometer's displacement for its mounting offset, and measures torso translation over each policy interval. The Actor receives body-frame IMU velocity. The GPS columns in the CSV provide an independent reference. This estimator assumes a stationary start and accumulates drift during motion.

Logs go to `sac_isaac_lab/runtime/naoserver_actor/`. Rows correspond to policy decisions. Measured joint angles come from the incoming frame and targets apply to the following frames. The first GPS velocity is blank because it needs two policy frames. The client stops on the training tilt threshold or at the requested duration. The server-specific sensor mounting, foot-force proxy and joint layout are for this Webots world.

## Parallel walking resets

For `walk_forward_random_vx`, `walk_lateral`, and `walk_lateral_random_vx`, each robot resets at its own origin.
The controller restores the standing joint targets, clears velocity and effort targets,
and advances one control tick with the robot 10 cm above its configured spawn height.
It then writes the standing pose and zero velocities again, 3 mm above the configured
height so the foot collision boxes start clear of the floor. The configured settling
period starts here. The Actor receives its first observation after settling.

Before Start or Continue, only robot 0 performs the walking check. The standalone
PhysX walking check uses the same default. The shared scene still advances for all
robots. `check_resets` and `check_steps` set the trial count and actions per trial.
`check.json` records the scene size in `num_envs`, the tested IDs in `checked_env_ids`,
and zero steps for untested robots. No optimizer updates occur during the check.
Training then resets all configured robots and checks each robot as it settles.
Walking peers continue taking one action per control tick during individual resets.

## Policy Visualization

Open `Visualize Policy.cmd` or run the following in Windows PowerShell.

```powershell
Set-Location 'F:\project\walking2_interface'
powershell -NoProfile -ExecutionPolicy Bypass -File .\sac_isaac_lab\launch.ps1 -Mode visualize
```

On Windows the viewer uses Direct3D 12. It refreshes the viewport after each completed episode reset and policy step. Edit [visualization_config.json](visualization_config.json) to select the model.

| Field | Selection |
|---|---|
| `experiment` | Isaac experiment name, for example `walk_lateral_random_vx` |
| `run` | Directory relative to the experiment's `runs/`, including its `config_<hash>/` prefix if present. `latest` follows the project's `latest_run.txt` pointer. |
| `checkpoint` | `best_or_latest` prefers the newest evaluation batch containing a winning Actor, then the highest saved step in this run. `latest.pth` selects the highest step directly. A filename such as `step_00270000.pth` selects that exact checkpoint. |
| Explicit Actor path | Set `checkpoint` to a run-relative path such as `evaluation/<batch>/best_actor.pth` or an absolute local file. Raw Actor state dictionaries use the selected run's network configuration. Select the matching run for its environment and input semantics. |
| `initial_command` | Body-frame `vx`, `vy` (m/s) and heading rate `yaw_rate` (rad/s), within the saved environment's command ranges |
| `num_envs`, `headless` | The viewer uses the single-robot Evaluation stepping interface. The default opens one robot in the GUI. Headless playback ends at the first fall or episode time limit. |

In **NAO Policy Visualization**, drag the three sliders. The next policy action uses the updated observation. The controls remain available with telemetry disabled. **Reset episode** restores the saved initial pose, settles the robot, resets the episode counter and trail, and keeps the current command. After a fall or time limit, the viewer holds the last frame until reset. **Exit viewer** closes the app.

The ground uses the Webots direction-disc convention. World +X is 0°, world +Y is 90°, and positive yaw turns counterclockwise viewed from above. Both axes, the 10° grid with 30° labels, the rings (0.5 m by default), the start marker, trajectory, heading, velocity arrows and telemetry have independent switches under `display`. The disc has a 2 m radius to match the existing Isaac 4 m ground-scale mesh. Its fixed origin is the post-settle root projection. Displacement is the planar distance from that origin.

The green arrow projects the body command into the world XY plane using heading. The red arrow is the measured world XY displacement per control interval. Both use 3 m of arrow length per m/s. The yellow arrow above the robot shows heading. The cyan trail retains up to 8,192 points separated by at least 4 mm. Body actual velocities use the same full-attitude transform as Evaluation. Actual yaw rate uses wrapped heading differences. The separate world readout reports ground-plane velocity directly.

Playback restores the saved Actor configuration and weights, runs its deterministic forward pass, and uses the project's Isaac environment with the checkpoint's physical settings. Reward scoring is skipped during playback so a planar policy can receive stand or yaw commands even when its training Reward only accepts walking at zero commanded yaw. Tracking outside the training distribution depends on the selected policy. Generated Kit state stays under `runtime/kit_state`. Viewer geometry and conversion files are local to `runtime/visualization/<session>/`.

See the [verification report](tests/POLICY_VISUALIZATION.md) for the tested checkpoints and runtime coverage.

## Planar Actor evaluation

List one or more training run directories in `eval_config.json` under `runs`.
Paths may be absolute or relative to `sac_isaac_lab`. From the repository root run

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\sac_isaac_lab\launch.ps1 -Mode eval
```

Each run uses its saved configuration and its own checkpoints in the final
10,000 logged environment steps (end minus 10,000 excluded, end included).
Latest and recovery aliases with the same step and Actor weights count once.
With more than ten candidates, a common three-command screen (100 steps each,
25 warm-up steps) ranks by completed commands, then by planar error.
The top ten, or all candidates when there are fewer, receive the same ten
held-out body-frame commands with zero yaw rate. Each command starts from reset.
Falls count from step one. The score for a completed command is the Euclidean
distance between its target and its mean measured body velocity on steps 51–200.
The lowest mean error across ten completed commands wins. An exact tie favors
the later checkpoint. All evaluations run headless with deterministic actions.

Each run gets its own `evaluation/<batch>/report.md` and `results.json`.
A qualifying run also gets `best_actor.pth`, containing Actor weights,
architecture, configuration and source checkpoint identity.

For `walk_lateral_random_vx`, **Start Training** loads the numbered 50,000-step lateral SAC checkpoint from the experiment's `initial_models/<start_model_run>/` directory. Its `training.py` selects the source run. The launcher checks the manifest and SHA-256 before creating a run. It transfers the Actor, both Critics and their targets, entropy coefficient, Adam states and update count. The new environment step counter starts at zero with an empty Replay Buffer. **Continue Training** restores the selected run's checkpoint. Recovery checkpoints also restore the Replay Buffer.

## Where to find files

| Task | Location |
|---|---|
| Install Isaac dependencies, configure Warp, install NAO meshes, prepare the URDF, or move the runtime | [Environment setup tools](../environments/isaac_lab/setup/) |
| Configure the simulation time step, joint drives, and Isaac paths | [simulator_config.json](../environments/isaac_lab/setup/simulator_config.json) |
| Check the Isaac runtime and initial standing pose | [Runtime diagnostics](../environments/isaac_lab/diagnostics/) and [standing check](../environments/isaac_lab/check_standing.ps1) |
| Select the experiment, resume checkpoint, and devices | [config.json](config.json) |
| Set SAC hyperparameters | [training_config.json](training_config.json) |
| Find the training launcher, parallel training code, and offline checks | [runner](runner/) |
| Run regression tests, submit Slurm jobs, and monitor experiments | [Isaac environment tests](../environments/isaac_lab/tests/), [SAC tests](tests/), and [scripts](scripts/) |

From the repository root, run `& '.\environments\isaac_lab\setup\Install Isaac Dependencies.cmd'` to install dependencies. Use `Start Training.cmd`, `Continue Training.cmd`, and `Check Training.cmd` in this module for routine training.

In this module's `config.json`, `current_experiment` selects the experiment. The `continue_training.run` and `continue_training.checkpoint` fields select what to resume. On the first resume, the default combination of `latest` and `latest.pth` uses the experiment's latest exported model. Subsequent resumes use the latest progress saved locally for that model. The console prints the selected file under `Continue checkpoint`. To resume a specific run, give its directory relative to the experiment's `runs/`, for example `train_20261123T024754Z_1f09e7`. The entry points are `Start Training.cmd`, `Continue Training.cmd`, and `Check Training.cmd`.

The main local experiment is [walk_lateral_random_vx](experiments/training_trials/walk_lateral_random_vx/). The [root README](../README.md) explains how to start a run, resume training, and find the latest completed English report. To select the experiment explicitly, run the commands below from the repository root for the offline check, fixed-policy PhysX check, and training, respectively.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\sac_isaac_lab\launch.ps1 -Experiment walk_lateral_random_vx -Mode offline
powershell -NoProfile -ExecutionPolicy Bypass -File .\sac_isaac_lab\launch.ps1 -Experiment walk_lateral_random_vx -Mode check -Headless
powershell -NoProfile -ExecutionPolicy Bypass -File .\sac_isaac_lab\launch.ps1 -Experiment walk_lateral_random_vx -Mode train -Headless
```

`runner/configuration.py` builds the effective configuration from `environments/isaac_lab/setup/simulator_config.json`, the source SAC experiment, and the variant settings. The `omni` experiment uses BC from source experiment 002 with its own reward and curriculum. Before running the fixed-policy check and the selected mode, `runner/main.py` snapshots this module's `training/` code, the experiment reward, the model, and the physics environment in `environments/isaac_lab/`. Simulation assets live in `environments/isaac_lab/assets/` at the repository root. This module stores Kit state in `runtime/` and experiment configurations and new runs in `experiments/`.

## Parallel robots and devices on a local machine

In this module's [config.json](config.json), `num_envs.walk_lateral_random_vx` and `num_envs.walk_lateral` set the robot count for each lateral walking experiment. Both default to 4. The local launcher uses one robot for other experiments. Set `sim_device` for PhysX and `learner_device` for the SAC networks and optimizers. Each accepts `cuda:0` or `cpu`. The `headless` setting controls window visibility. Check Training displays the devices and robot count for the next launch. The offline check runs on the CPU. The Slurm multi-GPU launcher uses `--gpus` to select its collector count separately.

### Hyperparameters for walk_lateral_random_vx

| File | Settings |
|---|---|
| [Omnidirectional walking experiment](experiments/training_trials/walk_lateral_random_vx/training.py) | Command hold duration in steps, range of random forward and backward speeds, and lateral velocity sequence |
| [Shared walking configuration](config.json) | Velocity tracking reward scale, task settings, and expert BC manifest |
| [Isaac simulator configuration](../environments/isaac_lab/setup/simulator_config.json) | `walking` contains the physics substeps per action, servo gains, packet period, joint speed limits and motor speed scale |
| [Shared Isaac training hyperparameters](training_config.json) | `seed`, learning rates, network settings, gamma, tau, and entropy parameters under `sac`, plus batch size, replay buffer capacity, and checkpoint interval under `training` |

Walking experiments read their own command recipe and the module's `config.json` under `walking`. Keep shared task defaults there and experiment-specific commands in the owning directory. Loading, checkpoint migration, and snapshot creation must not read another experiment's configuration. The physics backend has its own [simulator settings](../environments/isaac_lab/setup/simulator_config.json). The shared BC Actor is selected by `walking.bc_manifest`.

All seven Isaac experiments share the module's `training_config.json`. The parameter `sac.actor_lr` sets the shared actor learning rate, and the top-level `total_env_steps` sets the training budget for `walk_lateral_random_vx`. Each run preserves its shared settings in `source/isaac_training_config.json`.

The model or session's `effective_config.json` records the settings used at launch. Total environment steps count transitions across all robots. Checkpoint recovery validates the original training configuration, including the robot count.

## Training reports

All seven experiments use [tracking_report.py](training/scripts/tracking_report.py). Local and multi-GPU runs write `<run>/report/index.html` on completion. Continue updates the report from the full training log. You can open the report offline. To regenerate it for a completed run, run `python sac_isaac_lab/training/scripts/tracking_report.py "<run_directory>"` from the repository root.

In the velocity plot, select a robot and a training step range to compare each velocity command with the actual mean velocity over that command segment. Every 1,000 global environment steps, the report aggregates per-step absolute errors for vx and vy and the planar velocity error. Turning experiments also report wz error. Each window includes the sample count, falls, mean reward, and command coverage.

The report compares the first 25,000 steps with the last 10,000, showing the mean error in each window and the relative reduction. The windows are disjoint once the run reaches 35,000 steps. When the initial error is zero, the report shows only the means.

## Checkpoint recovery

Runs with the same training configuration share `runs/config_<hash>/`. Each launch of `Start Training.cmd` creates a separate `train_<id>/` model directory there. With the same configuration, `Continue Training.cmd` writes to the original model's `training.csv` and `checkpoints/`. Launch diagnostics, snapshots, and recovery information are stored in the model directory or under its `sessions/` directory.

On recovery, the launcher checks the checkpoint's step and update counts. If the CSV extends beyond the checkpoint, it saves the extra rows in the current session's `training_after_checkpoint.rows`. When resuming an earlier step, it archives later checkpoints in `previous_checkpoints/`. A full recovery checkpoint includes the replay buffer and random number generator state. Increasing only the training budget and running Continue keeps output in the selected model directory. When a new run reaches its budget, `checkpoints/recovery_latest.pth` stores the replay buffer, optimizer state, and random number generator state from the final step. Training resumes at the following step. The first resume from the old layout imports the selected model's history. The old paths remain readable.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\sac_isaac_lab\launch.ps1 -Experiment walk_lateral_random_vx -Mode train -Headless -Resume '.\sac_isaac_lab\experiments\training_trials\walk_lateral_random_vx\runs\config_<hash>\train_<id>\checkpoints\recovery_latest.pth'
```

Single-GPU output for the main local experiment is under `sac_isaac_lab/experiments/training_trials/walk_lateral_random_vx/runs/`. Keep the original run's `training.csv` for recovery validation. Resuming a regular step checkpoint starts with an empty replay buffer.

## Multi-GPU training and troubleshooting

For Linux/Slurm, configure `ISAACLAB_PATH` and the Isaac Python environment before submitting from the repository root. Pass `--experiment omni` explicitly to run `omni`. The multi-GPU launcher defaults to `omni_step` when this argument is omitted.

```bash
sbatch --gpus=2 sac_isaac_lab/scripts/train_multigpu.sbatch --experiment omni --gpus 2
```

Each visible GPU runs an independent headless worker. All workers send transitions to a single learner. To resume, pass `--resume <multi_gpu_run>/checkpoints/recovery_latest.pth` to the same launcher and keep the original collector count and task configuration. Single-GPU and multi-GPU runs have separate checkpoint formats.

`runner/walk_batch.py` manages SAC sampling and updates on one device. `environments/isaac_lab/batched_environment.py` manages parallel robots, records physics state for failing environments, and retries resets. `runner/multigpu_worker.py` handles per-GPU checks and forwards errors. For diagnostics, start with the run's `status.json`, then inspect the reset records for that mode, the worker directories, and the Kit logs. Multi-GPU output goes under the experiment's `multi_gpu_runs/` directory.

## Available experiments

Set `current_experiment` in this module's `config.json`.

| Experiment | Directory | Training task |
|---|---|---|
| [`004`](experiments/training_trials/004/) | `training_trials` | Turn continuously in both yaw directions, resetting to a standing pose |
| [`omni`](experiments/poor_performance/omni/) | `poor_performance` | Start with BC from SAC 002 and introduce diagonal, lateral, and backward walking in stages, alternating walking and turning |
| [`omni_step`](experiments/poor_performance/omni_step/) | `poor_performance` | Run the omni task with stepped yaw commands |
| [`walk_only`](experiments/training_trials/walk_only/) | `training_trials` | Walk at a fixed forward speed |
| [`walk_variable`](experiments/training_trials/walk_variable/) | `training_trials` | Change forward or backward speed in segments |
| [`walk_lateral`](experiments/training_trials/walk_lateral/) | `training_trials` | Vary lateral speed while keeping forward speed fixed |
| [`walk_lateral_random_vx`](experiments/training_trials/walk_lateral_random_vx/) | `training_trials` | Sample a forward or backward speed each cycle and combine it with a lateral speed sequence |


## Local assets and installation

Set the Isaac Python, Isaac Sim, Isaac Lab, and mesh paths in `environments/isaac_lab/setup/simulator_config.json`. In the same `setup/` directory, `Install Isaac Dependencies.cmd` installs dependencies, `Install NAO Meshes.cmd` installs geometry, and `Prepare NAO Asset.cmd` prepares the URDF. Run `environments/isaac_lab/diagnostics/Check Isaac Runtime.cmd` to check an empty scene and `environments/isaac_lab/Check Isaac Standing.cmd` to check the standing pose.

In PowerShell, run `& '.\environments\isaac_lab\setup\Move Isaac Runtime.cmd'` to install the runtime in `F:\issac\nao-runtime`. The script rebuilds the Python environment offline from existing dependencies, validates it, and updates `runtime_root` in `config.json`. Use `--destination` to select a different directory outside the project. Set `kit_state_root` separately for Kit user scripts and settings.
