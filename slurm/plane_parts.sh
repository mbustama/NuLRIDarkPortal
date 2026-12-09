#!/bin/bash
#SBATCH --job-name=nulri-part
#SBATCH --output=logs/slurm_%x_%A_%a.out
#SBATCH --error=logs/slurm_%x_%A_%a.err
#SBATCH --partition=tycho1_short
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
# One point of a plane per task, at the same time as the plane's other points (tools/plane_parts.py; 2026-12-07, his
# "Do 1-3"): PARTS=<list file> with lines "<part config> <i,j> <repair passes> [research]", made by
# tools/plane_parts.py make; "research" searches the point again over the lightest mass (NULRI_SCAN_RESEARCH).
# The point's solver runs in parallel on the workers, a run asked for alone on every thread (NULRI_SCAN_RUNNERS=1);
# workers = half the Slurm CPUs (two hardware threads per core on tycho1). Usage, from the repository root:
#   sbatch --array=0-<n-1> --export=ALL,PARTS=<list> slurm/plane_parts.sh
source slurm/common.sh
mapfile -t L < "${PARTS:?set PARTS}"
read -r C IX P R <<< "${L[$SLURM_ARRAY_TASK_ID]}"
W=$(( ${SLURM_CPUS_PER_TASK:-2} / 2 ))
export NULRI_SCAN_RUNNERS=1 NULRI_SCAN_ONLY="$IX"
[ "$R" = research ] && export NULRI_SCAN_RESEARCH="$IX"
echo "part $C point $IX repair passes $P ${R:-} workers $W"
python -m analysis "$C" --planes --workers "$W" --repair-passes "$P"
echo "exit $?"
