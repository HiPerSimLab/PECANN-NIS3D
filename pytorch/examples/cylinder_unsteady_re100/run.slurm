#!/bin/bash
# One march of the paper setup (t = 0 -> 90) as a single job:
#     sbatch run.slurm
# Other settings: sbatch run.slurm --t_end 1 --run-name try           (extra arguments are passed to main.py)
# Continue a march: sbatch run.slurm --restart runs/re100_dt0.25_seed0 --t_start 30
# Add the partition / account lines your cluster needs. Slurm's own log goes to slurm-<job>.out here;
# everything the run writes goes to runs/<run_name>/.
#SBATCH --job-name=nis3d_cyl100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm-%x-%j.out

# activate the environment that has nis3d installed, e.g.
# source ~/venvs/nis3d/bin/activate
python -u main.py "$@"
