#!/bin/bash
#SBATCH --job-name=nulri-finish
#SBATCH --output=logs/slurm_%x_%A_%a.out
#SBATCH --error=logs/slurm_%x_%A_%a.err
#SBATCH --partition=tycho1_short
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
# A plane's own run after its parts are merged (tools/plane_parts.py; 2026-12-07): it resumes from the checkpoint,
# runs any repair pass not yet done (points one after another, runs in parallel) and writes the summary.
# FINISH=<list file> of configurations, one per array task. Usage, from the repository root:
#   sbatch --array=0-<n-1> --export=ALL,FINISH=<list> slurm/plane_finish.sh
source slurm/common.sh
mapfile -t L < "${FINISH:?set FINISH}"
C=${L[$SLURM_ARRAY_TASK_ID]}
W=$(( ${SLURM_CPUS_PER_TASK:-2} / 2 ))
export NULRI_SCAN_RUNNERS=1
unset NULRI_SCAN_ONLY
echo "finish $C workers $W"
python -m analysis "$C" --planes --workers "$W"
echo "exit $?"
