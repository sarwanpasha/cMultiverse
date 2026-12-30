#!/bin/bash
# Submit the from-scratch study on TACC Vista.
# gg limits: whole nodes, 48 h, 20 running jobs and 40 submitted jobs per user.
# usage:
#   export ALLOCATION=<Vista project code>   # only if the login has several projects
#   bash jobs/vista/submit_study.sh
#   PREP_JOB=<id> DATASETS="crohn kidney_40" bash jobs/vista/submit_study.sh
#   SKIP_PREP=1 DATASETS="sim_r1" bash jobs/vista/submit_study.sh
set -eo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
# shellcheck disable=SC1091
source jobs/vista/env.sh

ALLOC_ARGS=()
if [ -n "${ALLOCATION:-}" ]; then ALLOC_ARGS=(-A "$ALLOCATION"); fi

# TACC prints a login banner on stdout, so sbatch --parsable is not always a bare job id.
sbatch_job_id() {
  local out rc=0
  out=$(sbatch --parsable "$@" 2>&1) || rc=$?
  local jid
  jid=$(printf '%s\n' "$out" | grep -Eo '^[0-9]+' | tail -n 1 || true)
  if [ -z "$jid" ]; then
    jid=$(printf '%s\n' "$out" | grep -Eo '[0-9]{3,}' | tail -n 1 || true)
  fi
  if [ "$rc" -ne 0 ] || [ -z "$jid" ]; then
    printf '%s\n' "$out" >&2
    return 1
  fi
  printf '%s\n' "$jid"
}

is_submit_limit() {
  printf '%s\n' "$1" | grep -q 'QOSMaxSubmitJobPerUserLimit'
}

kind_of() {
  case "$1" in
    covid_20|covid_40|lupus_40|crohn|kidney_40) echo disease ;;
    *) echo marker ;;
  esac
}

DEFAULT_DATASETS=(
  sim_r1 sim_r2 sim_r2b sim_r4 sim_r4b
  pbmc_s0 pbmc_s1 pbmc_s2 pbmc_5k pbmc_25k
  hlca cite_pbmc10k cite_hao
  covid_20 covid_40 lupus_40 crohn kidney_40
)

if [ -n "${DATASETS:-}" ]; then
  # Accept comma- or space-separated names.
  IFS=', ' read -r -a SELECTED <<< "$DATASETS"
else
  SELECTED=("${DEFAULT_DATASETS[@]}")
fi

prep=""
dep_args=()
if [ -n "${PREP_JOB:-}" ]; then
  prep="$PREP_JOB"
  dep_args=(--dependency=afterok:"$prep")
  echo "prep skipped; using PREP_JOB $prep"
elif [ "${SKIP_PREP:-0}" = "1" ]; then
  echo "prep skipped; dataset jobs have no prep dependency"
else
  prep=$(sbatch_job_id "${ALLOC_ARGS[@]}" jobs/vista/prep_node.sbatch)
  dep_args=(--dependency=afterok:"$prep")
  echo "prep $prep"
fi

submitted=()
failed=()
limit_hit=0
for name in "${SELECTED[@]}"; do
  [ -z "$name" ] && continue
  kind=$(kind_of "$name")
  set +e
  out=$(sbatch --parsable -J "multiverse_${name}" "${ALLOC_ARGS[@]}" "${dep_args[@]}" \
        jobs/vista/dataset_node.sbatch "$name" "$kind" 2>&1)
  rc=$?
  set -e
  jid=$(printf '%s\n' "$out" | grep -Eo '^[0-9]+' | tail -n 1 || true)
  if [ -z "$jid" ]; then
    jid=$(printf '%s\n' "$out" | grep -Eo '[0-9]{3,}' | tail -n 1 || true)
  fi
  if [ "$rc" -eq 0 ] && [ -n "$jid" ]; then
    echo "CHAIN $name $kind $jid"
    submitted+=("$name")
  else
    echo "SUBMIT_FAILED $name" >&2
    printf '%s\n' "$out" >&2
    failed+=("$name")
    if is_submit_limit "$out"; then
      limit_hit=1
      echo "Hit QOSMaxSubmitJobPerUserLimit; remaining datasets were not submitted." >&2
      seen=0
      for rest in "${SELECTED[@]}"; do
        if [ "$seen" -eq 1 ]; then
          failed+=("$rest")
        fi
        if [ "$rest" = "$name" ]; then
          seen=1
        fi
      done
      break
    fi
  fi
done

echo "Submitted ${#submitted[@]} dataset jobs: ${submitted[*]:-none}"
if [ "${#failed[@]}" -gt 0 ]; then
  echo "Not submitted: ${failed[*]}" >&2
fi
echo "Monitor with: squeue -u \$USER"
if [ "$limit_hit" -eq 1 ] || [ "${#failed[@]}" -gt 0 ]; then
  exit 1
fi
