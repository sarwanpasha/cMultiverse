#!/bin/bash
# Submit the full from-scratch study on TACC Vista.
# gg limits: whole nodes, 48 h, 20 running jobs and 40 submitted jobs per user.
# One prep job plus one packed node job per dataset stays inside those limits.
# usage:
#   export ALLOCATION=<Vista project code>   # only if the login has several projects
#   bash jobs/vista/submit_study.sh
set -eo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
# shellcheck disable=SC1091
source jobs/vista/env.sh

ALLOC_ARGS=()
if [ -n "${ALLOCATION:-}" ]; then ALLOC_ARGS=(-A "$ALLOCATION"); fi

prep=$(sbatch --parsable "${ALLOC_ARGS[@]}" jobs/vista/prep_node.sbatch)
echo "prep $prep"

submit_one() {
  local name=$1 kind=$2
  local jid
  jid=$(sbatch --parsable "${ALLOC_ARGS[@]}" --dependency=afterok:"$prep" \
        jobs/vista/dataset_node.sbatch "$name" "$kind")
  echo "CHAIN $name $kind $jid"
}

for name in sim_r1 sim_r2 sim_r2b sim_r4 sim_r4b pbmc_s0 pbmc_s1 pbmc_s2 pbmc_5k pbmc_25k hlca cite_pbmc10k cite_hao; do
  submit_one "$name" marker
done
for name in covid_20 covid_40 lupus_40 crohn kidney_40; do
  submit_one "$name" disease
done

echo "Submitted 19 jobs. Monitor with: squeue -u \$USER"
echo "If a disease job approaches the 48 h limit, resubmit dataset_node.sbatch; finished lattice and cond task files are skipped only by the lattice writer, so delete incomplete cond outputs before a partial rerun."
