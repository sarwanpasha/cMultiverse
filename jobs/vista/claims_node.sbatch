#!/bin/bash
#SBATCH -J multiverse_claims
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 24:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
# usage: sbatch jobs/vista/claims_node.sbatch <dataset> [lattice_dir]
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# shellcheck disable=SC1091
source jobs/vista/env.sh
NAME=${1:?dataset}
LDIR=${2:-lattice}
NTASK=${LATTICE_TASKS:-25}
CONC=${CLAIMS_CONCURRENCY:-8}
CMDFILE=$(mktemp)
for t in $(seq 0 $((NTASK - 1))); do
  printf 'python src/claims.py --name %q --task %q --lattice_dir %q\n' "$NAME" "$t" "$LDIR" >> "$CMDFILE"
done
bash jobs/vista/pack_run.sh "$CONC" "$CMDFILE"
rm -f "$CMDFILE"
