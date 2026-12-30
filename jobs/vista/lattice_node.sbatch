#!/bin/bash
#SBATCH -J multiverse_lattice
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 48:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
# One exclusive Grace-Grace node (144 cores, ~237 GB). Vista rejects --mem and --gres.
# Packs every (nhvg, norm) lattice task for one dataset onto the node.
# usage: sbatch jobs/vista/lattice_node.sbatch <dataset> [extra run_lattice args]
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# shellcheck disable=SC1091
source jobs/vista/env.sh
NAME=${1:?dataset}
shift || true
EXTRA=("$@")
NCPU=${SLURM_CPUS_ON_NODE:-144}
# Each lattice task already parallelizes (ncomp, k) units. Keep a few tasks in flight
# without exceeding node memory: Pearson residuals densify the count matrix.
CONC=${LATTICE_CONCURRENCY:-4}
JOBS=$(( NCPU / CONC ))
[ "$JOBS" -lt 1 ] && JOBS=1
NTASK=${LATTICE_TASKS:-25}
CMDFILE=$(mktemp)
for t in $(seq 0 $((NTASK - 1))); do
  printf 'python src/run_lattice.py --name %q --task %q --jobs %q' "$NAME" "$t" "$JOBS" >> "$CMDFILE"
  for x in "${EXTRA[@]}"; do printf ' %q' "$x" >> "$CMDFILE"; done
  printf '\n' >> "$CMDFILE"
done
echo "lattice $NAME tasks=$NTASK concurrency=$CONC jobs_per_task=$JOBS extra=${EXTRA[*]}"
bash jobs/vista/pack_run.sh "$CONC" "$CMDFILE"
rm -f "$CMDFILE"
