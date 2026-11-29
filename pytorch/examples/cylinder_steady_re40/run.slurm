#!/bin/bash
# Five trials of the paper setup as a Slurm array (one trial per task):
#     sbatch run.slurm
# Other settings: sbatch run.slurm --outlet dpdn+dudn+dvdn      (extra arguments are passed to main.py)
# Add the partition / account lines your cluster needs. Slurm's own log goes to slurm-<job>_<task>.out here;
# everything the run writes goes to runs/<run_name>/.
#SBATCH --job-name=nis3d_cyl40
#SBATCH --array=1-5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-%x-%A_%a.out

# activate the environment that has nis3d installed, e.g.
# source ~/venvs/nis3d/bin/activate
python -u main.py --trial "${SLURM_ARRAY_TASK_ID}" "$@"
