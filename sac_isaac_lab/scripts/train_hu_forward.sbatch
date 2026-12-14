#!/usr/bin/env bash
#SBATCH --job-name=nao-forward
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --output=hu-forward-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
root=/vol/tmp2/fengyuxi/nao-isaac
export ISAACLAB_PATH="$root/IsaacLab"
export PATH="$root/runtime/bin:$PATH"
export PYTHONNOUSERSITE=1
export OMNI_KIT_ACCEPT_EULA=YES
export XDG_CACHE_HOME="$root/cache"
export TMPDIR="$root/tmp"
export OMP_NUM_THREADS=1
export PYTHONPATH="$ISAACLAB_PATH/source/isaaclab:$ISAACLAB_PATH/source/isaaclab_assets:$ISAACLAB_PATH/source/isaaclab_tasks:$ISAACLAB_PATH/source/isaaclab_rl:${PYTHONPATH:-}"
exec "$root/runtime/bin/python" -u sac_isaac_lab/runner/main.py --mode train --experiment walk_forward_random_vx --headless
