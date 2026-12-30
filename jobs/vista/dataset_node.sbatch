#!/bin/bash
#SBATCH -J multiverse_dataset
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 48:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
# Run one dataset end-to-end on a single exclusive Grace-Grace node.
# usage: sbatch jobs/vista/dataset_node.sbatch <dataset> [marker|disease]
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# shellcheck disable=SC1091
source jobs/vista/env.sh
NAME=${1:?dataset}
KIND=${2:-marker}
NCPU=${SLURM_CPUS_ON_NODE:-144}

python src/compute_values.py --name "$NAME"

# Lattice: a few tasks in flight, each using a share of the 144 cores.
LCONC=${LATTICE_CONCURRENCY:-4}
LJOBS=$(( NCPU / LCONC ))
NTASK=${LATTICE_TASKS:-25}
CMD=$(mktemp)
for t in $(seq 0 $((NTASK - 1))); do
  echo "python src/run_lattice.py --name $NAME --task $t --jobs $LJOBS --cluster leiden,louvain" >> "$CMD"
done
bash jobs/vista/pack_run.sh "$LCONC" "$CMD"

CMD=$(mktemp)
for t in $(seq 0 $((NTASK - 1))); do
  echo "python src/claims.py --name $NAME --task $t --lattice_dir lattice" >> "$CMD"
done
bash jobs/vista/pack_run.sh "${CLAIMS_CONCURRENCY:-8}" "$CMD"

export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
python src/anova.py --name "$NAME"
python src/theory_check.py --name "$NAME"
python src/ground_truth.py --name "$NAME"

if [ "$KIND" = "disease" ]; then
  CMD=$(mktemp)
  for t in $(seq 0 $((NTASK - 1))); do
    echo "python src/cond_claims.py --name $NAME --task $t --lattice_dir lattice --de_methods welch,deseq2,edger,wilcoxon" >> "$CMD"
  done
  bash jobs/vista/pack_run.sh "${COND_CONCURRENCY:-6}" "$CMD"
  python src/cond_anova.py --name "$NAME"
  python src/boot_ref.py --name "$NAME" --B 200
fi
rm -f "$CMD"
echo "DATASET_OK $NAME"
