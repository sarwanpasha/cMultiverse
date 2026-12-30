#!/bin/bash
#SBATCH -J multiverse_values
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
# usage: sbatch jobs/vista/values_node.sbatch <dataset>
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# shellcheck disable=SC1091
source jobs/vista/env.sh
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
python src/compute_values.py --name "${1:?dataset}"
