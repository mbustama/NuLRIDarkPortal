#!/bin/bash
#SBATCH --job-name=nulri-sd-fast
#SBATCH --output=logs/slurm_%x_%A_%a.out
#SBATCH --error=logs/slurm_%x_%A_%a.err
#SBATCH --partition=tycho1_long
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --array=0-7
# The 8 forecast configurations of the Sun-decays rerun still open on 2026-12-07 evening (job 1174877 tasks 32, 38, 39,
# 41, 42, 56, 57, 59; analysis/configs/campaign_sd/list_fast.txt), resumed from their checkpoints (every finished point
# kept) with a plane's points one after another, each evaluation's solver runs in parallel on the 16 workers
# (NULRI_SCAN_RUNNERS=1, analysis/scans.py _PointRunners), and a run asked for alone computed in the main process on
# all 32 threads (scans._PointRunners raises the numba pin there; the workers keep one thread). The stopping rules are the campaign's
# (2026-12-07: loosened ones moved chi^2 by 0.087 at a point and saved no time: the fits take ~30 s of a point's
# minutes, the solver runs the rest; Tycho jobs 1195477, 1195573).
source slurm/common.sh
export NUMBA_NUM_THREADS=32 NULRI_SCAN_RUNNERS=1
mapfile -t CFGS < analysis/configs/campaign_sd/list_fast.txt
C=analysis/configs/campaign_sd/${CFGS[$SLURM_ARRAY_TASK_ID]}.json
echo "config $C"
python -m analysis "$C" --workers 16
echo "exit $?"
