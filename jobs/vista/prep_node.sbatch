#!/bin/bash
#SBATCH -J multiverse_prep
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
# Download and preprocess all 18 datasets. Census access needs outbound network;
# if compute nodes cannot reach the internet, run this script on a login node instead.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# shellcheck disable=SC1091
source jobs/vista/env.sh
python src/prep_all.py "$@"
