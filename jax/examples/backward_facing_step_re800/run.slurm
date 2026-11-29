#!/bin/bash
# Backward-facing step: trials 1-5 of the Table 3 setup, one array task each.
#     sbatch run.slurm
# Other settings (extra arguments go to main.py; the array index stays the trial number):
#     sbatch run.slurm --outlet_mode full
#     sbatch run.slurm --L_out 8 --n_dom_l 32000 --n_bc_side 1092
# Add the partition / account lines your cluster needs.
#SBATCH --job-name=jax_bfs
#SBATCH --array=1-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%A_%a.out

# activate the environment that has the packages of ../../requirements.txt, e.g.
# source ~/venvs/jax/bin/activate
export TF_CPP_MIN_LOG_LEVEL=3              # silence XLA's C++ info messages
export XLA_PYTHON_CLIENT_PREALLOCATE=false # don't grab 75 % of GPU memory at start-up
python -u main.py "$@"
