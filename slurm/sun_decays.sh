#!/bin/bash
#SBATCH --job-name=nulri-sd
#SBATCH --output=logs/slurm_%x_%A_%a.out
#SBATCH --error=logs/slurm_%x_%A_%a.err
#SBATCH --partition=tycho1_short,astro3_short
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --array=0-39
# The rerun with the decays from the Sun on (2026-12-06; docs/dev/SUN_EARTH_DECAYS_2026-12-06.md): one config of
# analysis/configs/campaign_sd (tools/mk_sun_decay_configs.py) per task, at most 16 points, 16 workers with 2 numba
# threads each (32 cores), the campaign's command (slurm/campaign_array.sh).
source slurm/common.sh
export NUMBA_NUM_THREADS=2
mapfile -t CFGS < analysis/configs/campaign_sd/list.txt
C=analysis/configs/campaign_sd/${CFGS[$SLURM_ARRAY_TASK_ID]}.json
echo "config $C"
python -m analysis "$C" --workers 16
echo "exit $?"
