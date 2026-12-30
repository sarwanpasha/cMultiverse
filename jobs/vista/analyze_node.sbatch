#!/bin/bash
#SBATCH -J multiverse_analyze
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
# usage: sbatch jobs/vista/analyze_node.sbatch <dataset>
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# shellcheck disable=SC1091
source jobs/vista/env.sh
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
NAME=${1:?dataset}
python src/anova.py --name "$NAME"
python src/theory_check.py --name "$NAME"
python src/ground_truth.py --name "$NAME"
