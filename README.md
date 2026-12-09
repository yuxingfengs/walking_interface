# NAO walking and turning

This repository contains three independent training modules: [DDPG-Webots](ddpg_webots/README.md), [SAC-Webots](sac_webots/README.md), and [SAC-Isaac Lab](sac_isaac_lab/README.md). This guide takes you from a fresh Windows setup to running the [walk_lateral_random_vx experiment](sac_isaac_lab/experiments/training_trials/walk_lateral_random_vx/).

The experiment trains NAO to walk in any direction on a plane. Each robot samples a forward or backward velocity `vx` between −0.11 and +0.11 m/s every 800 local control steps. Every 100 steps it advances through the lateral velocity sequence `vy` (0, +0.04, +0.08, +0.04, 0, −0.04, −0.08, −0.04 m/s). Combining the two commands produces diagonal motion while the target yaw rate stays at `wz = 0`.

## 1. Clone the repository and download the initial model

Install Git and Git LFS, then run the following commands in Windows PowerShell. Run the remaining commands from the cloned repository.

```powershell
git lfs install
git clone --branch nao-gym-interface https://github.com/yuxingfengs/walking_interface.git walking2_interface
Set-Location .\walking2_interface
git lfs pull
Test-Path '.\sac_isaac_lab\Start Training.cmd'
```

The last command should return `True`. If it returns `False`, ask the maintainer for the branch, commit, or project archive that contains the reorganized training modules.

**Each new run starts SAC training at step 0 with an actor pretrained by behavior cloning (BC) on expert walking demonstrations.** After running `git lfs pull`, check that the following directory contains `manifest.json` and the actor file it names.

```text
sac_isaac_lab/experiments/training_trials/walk_only/bc/webots_forward/
```

The launcher checks the BC actor against the SHA-256 digest in the manifest. Continue restores the selected model and its training progress. To continue someone else's run, you need its checkpoint and original training log.

## 2. Install Isaac outside the repository

These examples use `D:\Isaac\sim-5.0.0` for Isaac Sim and `D:\Isaac\nao-runtime` for the runtime environment. Substitute your own installation paths.

1. Use Windows with an NVIDIA GPU and driver supported by Isaac Sim 5.0, and install Git. Download **Isaac Sim 5.0.0 for Windows (standalone)** and extract it so that `python.bat`, `kit/`, and `site/` are directly inside the installation directory. The project uses **Isaac Lab v2.2.1 and Python 3.11**. [NVIDIA binary installation guide](https://isaac-sim.github.io/IsaacLab/v2.2.1/source/setup/installation/binaries_installation.html)
2. Use the Python interpreter bundled with Isaac Sim to create an isolated environment and clone the matching Isaac Lab release. Run the first-time setup commands below in the same PowerShell window.

```powershell
$simDir = 'D:\Isaac\sim-5.0.0'
$runtimeDir = 'D:\Isaac\nao-runtime'
New-Item -ItemType Directory -Force $runtimeDir | Out-Null
git clone --branch v2.2.1 --depth 1 https://github.com/isaac-sim/IsaacLab.git "$runtimeDir\IsaacLab"
& "$simDir\kit\python\python.exe" -m venv --without-pip --system-site-packages "$runtimeDir\python"
$isaacPython = "$runtimeDir\python\Scripts\python.exe"
[IO.File]::WriteAllText("$runtimeDir\python\Lib\site-packages\isaac_binary.pth", "$simDir\site")
& $isaacPython -m pip --version
& $isaacPython -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

For GPU training, the CUDA availability check should print `True`. The isolated environment loads Isaac Sim's Python modules and PyTorch through `isaac_binary.pth`.

## 3. Configure the experiment

### [Training launcher settings](sac_isaac_lab/config.json)

| Setting | Purpose |
|---|---|
| `current_experiment` | Selects the experiment to launch. |
| `continue_training.run` | Selects the run to resume. The default, `latest`, selects the run containing the current experiment's latest exported model. You can also specify `train_<id>` or `config_<hash>/train_<id>`. |
| `continue_training.checkpoint` | With `latest` and `latest.pth`, Continue starts from the exported model. If you have already resumed that model locally, it selects the checkpoint with the highest saved step in the same training history. At the same step, it prefers `recovery_latest.pth` because it includes the replay buffer. To resume an earlier step, specify the run directory and the `step_*.pth` filename. Resuming requires the corresponding `training.csv`. |
| `runtime_root`, `kit_state_root` | Set the external Isaac runtime directory and the directory for Kit user state, respectively. |
| `sim_device`, `learner_device` | Select the devices for physics simulation and SAC network updates, respectively. |
| `num_envs`, `headless` | Set the number of parallel robots per experiment and whether to hide the simulation window. |

### [Isaac simulator settings](environments/isaac_lab/setup/simulator_config.json)

| Setting | Purpose |
|---|---|
| `isaac_sim_path`, `isaac_lab_path` | Point to the Isaac Sim installation and the Isaac Lab source tree, respectively. |
| `isaac_python` | Selects the Python interpreter for training and offline checks. Paths starting with `runtime/` are resolved relative to `runtime_root`. |
| `asset`, `urdf_source`, `nao_meshes_path` | Point to the simulated NAO model, its source URDF, and the robot mesh directory, respectively. |

### [Shared SAC training settings](sac_isaac_lab/training_config.json)

| Setting | Purpose |
|---|---|
| `seed` | Sets the training random seed. |
| `total_env_steps` | Sets the walking experiment's total training budget, counting environment steps across all parallel robots. |
| `sac.actor_lr`, `sac.critic_lr` | Set the actor and critic learning rates, respectively. |
| `training.batch_size`, `training.replay_size` | Set the number of transitions sampled per update and the replay buffer capacity. |
| `training.checkpoint_every` | Sets the interval, in environment steps, between numbered checkpoints. |

## 4. Install dependencies and verify the setup

```powershell
& '.\environments\isaac_lab\setup\Install Isaac Dependencies.cmd'
& '.\sac_isaac_lab\Check Training.cmd'
& '.\environments\isaac_lab\diagnostics\Check Isaac Runtime.cmd'
```

The first command installs the Isaac Lab core packages, h5py, the required Warp version, and the Kit extensions in the environment you created. The second checks the selected experiment's model, configuration, and assets. Look for `offline_contract_passed`, `runtime_ready: true`, and `asset_ready: true`. The third launches an empty Isaac scene and should report a `status` of `passed`. If NAO geometry is missing, restore the meshes in `environments/isaac_lab/assets/nao_meshes/` and the source URDF, then run `environments/isaac_lab/setup/Prepare NAO Asset.cmd`.

## 5. Start training and open the report

| Task | PowerShell command from the repository root |
|---|---|
| Start a new run with the experiment's initial model | `& '.\sac_isaac_lab\Start Training.cmd'` |
| Resume a run | Select the run and checkpoint under `continue_training` in the module's `config.json`, then run `& '.\sac_isaac_lab\Continue Training.cmd'`. |

To extend a completed run, increase `total_env_steps` in `sac_isaac_lab/training_config.json`. For example, to add 20,000 steps after step 260,000, set the total to 280,000 and run Continue. Recovery checkpoints validate the saved configuration. When moving a run to another computer, also check its absolute paths and assets.

At the end of training, open the path printed after `SAC report:` to read the English report. Each new run uses the following layout.

```text
sac_isaac_lab/experiments/training_trials/walk_lateral_random_vx/
  training.py                     Velocity commands and initial model selection
  runs/config_<hash>/train_<id>/
    effective_config.json         Configuration used for this run
    training.csv                  Per-step training log
    checkpoints/                  Model and recovery checkpoints
    report/index.html             English report for viewing in a browser
```

## Other project directories

| Directory | Contents |
|---|---|
| [environments/](environments/) | Webots and Isaac Lab simulation code, robot assets, setup tools, and diagnostics |
| [sac_isaac_lab/runner/](sac_isaac_lab/runner/) and [training/](sac_isaac_lab/training/) | Isaac experiment configuration, launchers, parallel sampling, SAC, and reporting |
| [DDPG-Webots experiments](ddpg_webots/experiments/README.md) | Experiment configurations, initialization assets, and launchers. See the selected experiment's `runs_root` for results. |
| [SAC-Webots experiments](sac_webots/data/experiments/) | Experiment configurations, rewards, BC assets, and runs. Training starts from [sac_webots/](sac_webots/). |
| [expert/](expert/) | Expert demonstrations and derived data |
