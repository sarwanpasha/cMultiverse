#!/bin/bash
#SBATCH -J multiverse_cond
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 48:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
# Disease claims reuse cached lattice partitions. DE methods are evaluated after matching.
# usage: sbatch jobs/vista/cond_node.sbatch <dataset> [extra cond_claims args]
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# shellcheck disable=SC1091
source jobs/vista/env.sh
NAME=${1:?dataset}
shift || true
EXTRA=("$@")
NTASK=${LATTICE_TASKS:-25}
# DESeq2 / edgeR are heavier than the Welch test; fewer concurrent tasks.
CONC=${COND_CONCURRENCY:-6}
CMDFILE=$(mktemp)
for t in $(seq 0 $((NTASK - 1))); do
  printf 'python src/cond_claims.py --name %q --task %q' "$NAME" "$t" >> "$CMDFILE"
  for x in "${EXTRA[@]}"; do printf ' %q' "$x" >> "$CMDFILE"; done
  printf '\n' >> "$CMDFILE"
done
bash jobs/vista/pack_run.sh "$CONC" "$CMDFILE"
rm -f "$CMDFILE"
python src/cond_anova.py --name "$NAME"
