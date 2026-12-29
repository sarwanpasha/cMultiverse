#!/bin/bash
# Shared Vista paths. Source from job scripts.
# Durable outputs live on $WORK because $SCRATCH is purged after ~10 days.
# Conda environments live on $SCRATCH (TACC recommendation) with a copy note in the README.

export SCM_USER_SCRATCH="${SCM_USER_SCRATCH:-${SCRATCH:-/scratch/11592/sali4}}"
export SCM_WORK="${SCM_WORK:-${WORK:-/work}}"
export SCMULTIVERSE_ROOT="${SCMULTIVERSE_ROOT:-$SCM_WORK/scMultiverse}"
export SCM_ENV="${SCM_ENV:-$SCM_USER_SCRATCH/scmultiverse-env}"
export SCM_DATA="${SCM_DATA:-$SCMULTIVERSE_ROOT/data}"
export SCM_RESULTS="${SCM_RESULTS:-$SCMULTIVERSE_ROOT/results}"

mkdir -p "$SCMULTIVERSE_ROOT" "$SCM_DATA" "$SCM_RESULTS" "$SCMULTIVERSE_ROOT/logs"

if [ -f "$SCM_ENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$SCM_ENV/bin/activate"
elif [ -f "$SCMULTIVERSE_ROOT/env/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$SCMULTIVERSE_ROOT/env/bin/activate"
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-1}"
