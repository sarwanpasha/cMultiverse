#!/bin/bash
# Shared Vista paths. Source from job scripts.
# Durable outputs live on $WORK because $SCRATCH is purged after ~10 days.
# Conda environments live on $SCRATCH (TACC recommendation).
# Prefix environments created with `conda create -p` often have no bin/activate,
# so activation goes through conda.sh.

export SCM_USER_SCRATCH="${SCM_USER_SCRATCH:-${SCRATCH:-/scratch/11592/sali4}}"
export SCM_WORK="${SCM_WORK:-${WORK:-/work}}"
export SCMULTIVERSE_ROOT="${SCMULTIVERSE_ROOT:-$SCM_WORK/scMultiverse}"
export SCM_ENV="${SCM_ENV:-$SCM_USER_SCRATCH/scmultiverse-env}"
export SCM_RENV="${SCM_RENV:-$SCM_USER_SCRATCH/scmultiverse-renv}"
export MAMBA_ROOT="${MAMBA_ROOT:-$SCM_USER_SCRATCH/miniforge3}"
export SCM_DATA="${SCM_DATA:-$SCMULTIVERSE_ROOT/data}"
export SCM_RESULTS="${SCM_RESULTS:-$SCMULTIVERSE_ROOT/results}"

mkdir -p "$SCMULTIVERSE_ROOT" "$SCM_DATA" "$SCM_RESULTS" "$SCMULTIVERSE_ROOT/logs"

_scm_activate_python() {
  if [ -f "$SCM_ENV/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$SCM_ENV/bin/activate"
    return 0
  fi
  if [ -f "$MAMBA_ROOT/etc/profile.d/conda.sh" ] && [ -x "$SCM_ENV/bin/python" ]; then
    # shellcheck disable=SC1091
    source "$MAMBA_ROOT/etc/profile.d/conda.sh"
    conda activate "$SCM_ENV"
    return 0
  fi
  if [ -f "$SCMULTIVERSE_ROOT/env/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$SCMULTIVERSE_ROOT/env/bin/activate"
    return 0
  fi
  echo "WARNING: no Python environment activated; jobs may use the system interpreter" >&2
  return 0
}

_scm_activate_python

# R/edgeR live in a separate prefix because they do not solve into the Python env on aarch64.
# Put that Rscript ahead of the Python env, but keep the analysis Python first.
if [ -x "$SCM_RENV/bin/Rscript" ]; then
  export PATH="$SCM_RENV/bin:$PATH"
fi
if [ -x "$SCM_ENV/bin/python" ]; then
  export PATH="$SCM_ENV/bin:$PATH"
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-1}"
