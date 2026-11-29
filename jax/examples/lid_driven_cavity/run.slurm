#!/bin/bash
# App. C scaling study: one array task per point set (0: 5000/64, 1: 10000/128, 2: 20000/256).
#     sbatch run.slurm
# For a timing run give each task a whole node (remove one '#' from the --exclusive line):
# other jobs on the node slow the clock. Add the partition / account lines your cluster needs.
#SBATCH --job-name=jax_ldc_scaling
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-%x-%A_%a.out
##SBATCH --exclusive

# activate the environment that has the packages of ../../requirements.txt, e.g.
# source ~/venvs/jax/bin/activate
export TF_CPP_MIN_LOG_LEVEL=3              # silence XLA's C++ info messages
export XLA_PYTHON_CLIENT_PREALLOCATE=false # don't grab 75 % of GPU memory at start-up
python -u main.py
