#!/bin/bash
# Create an aarch64 Python environment for TACC Vista (Grace / gg).
# Run on a login node or, preferably, a compute node:
#   bash jobs/vista/setup_env.sh
# R/edgeR are installed in a separate prefix, $SCM_RENV, because they do not
# solve into the Python environment on aarch64:
#   bash jobs/vista/setup_env.sh
#   INSTALL_R_EDGER=0 bash jobs/vista/setup_env.sh   # Python only
set -eo pipefail

ARCH=$(uname -m)
echo "architecture: $ARCH"
if [ "$ARCH" != "aarch64" ]; then
  echo "warning: Vista compute nodes are aarch64; this host is $ARCH" >&2
fi

SCRATCH_DIR="${SCRATCH:-/scratch/11592/sali4}"
WORK_DIR="${WORK:-/work}"
ENV_PREFIX="${SCM_ENV:-$SCRATCH_DIR/scmultiverse-env}"
RENV_PREFIX="${SCM_RENV:-$SCRATCH_DIR/scmultiverse-renv}"
MAMBA_ROOT="${MAMBA_ROOT:-$SCRATCH_DIR/miniforge3}"
REPO_ROOT=$(cd "$(dirname "$0")/../.." && pwd)

if [ ! -x "$MAMBA_ROOT/bin/conda" ]; then
  echo "Installing Miniforge for linux-aarch64 into $MAMBA_ROOT"
  curl -fsSL -o /tmp/miniforge.sh \
    "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh"
  bash /tmp/miniforge.sh -b -p "$MAMBA_ROOT"
fi

# shellcheck disable=SC1091
source "$MAMBA_ROOT/etc/profile.d/conda.sh"
conda activate base

if [ ! -x "$ENV_PREFIX/bin/python" ]; then
  conda create -y -p "$ENV_PREFIX" python=3.12
fi
conda activate "$ENV_PREFIX"

# conda-forge / bioconda builds exist for linux-aarch64 for the compiled stack.
# pydeseq2 is noarch. Avoid pip builds of tiledbsoma on ARM when the conda package is available.
conda install -y -c conda-forge -c bioconda \
  numpy scipy pandas scikit-learn statsmodels h5py anndata scanpy \
  harmonypy leidenalg igraph pynndescent python-igraph networkx \
  matplotlib joblib pydeseq2 tiledbsoma-py cellxgene-census

python -c "import scanpy, pydeseq2, anndata; print('python stack ok', scanpy.__version__)"

if [ "${INSTALL_R_EDGER:-1}" = "1" ]; then
  echo "Installing R and Bioconductor edgeR into a separate env: $RENV_PREFIX"
  echo "They are not solved into the Python env; aarch64 solves hit libcurl/libdeflate/krb5 conflicts."
  echo "MAST and rpy2 are intentionally skipped: edgeR is called through Rscript."
  if [ ! -x "$RENV_PREFIX/bin/Rscript" ]; then
    conda create -y -p "$RENV_PREFIX" -c conda-forge -c bioconda r-base bioconductor-edger
  else
    conda install -y -p "$RENV_PREFIX" -c conda-forge -c bioconda r-base bioconductor-edger
  fi
  "$RENV_PREFIX/bin/Rscript" -e "library(edgeR); cat('edgeR', as.character(packageVersion('edgeR')), '\n')"
else
  echo "R/edgeR not installed. Disease claims will use the Python edgeR-style QL fallback."
  echo "Re-run with INSTALL_R_EDGER=1 to use Bioconductor edgeR."
fi

# Keep a durable copy of the environment spec; do not put the live env on $WORK (Lustre file-count limits).
mkdir -p "$WORK_DIR/scMultiverse"
echo "$ENV_PREFIX" > "$WORK_DIR/scMultiverse/env_prefix.txt"
echo "$RENV_PREFIX" > "$WORK_DIR/scMultiverse/renv_prefix.txt"
echo "Python environment ready: $ENV_PREFIX"
echo "R environment: $RENV_PREFIX"
echo "Repo: $REPO_ROOT"
echo "Activate with: source $MAMBA_ROOT/etc/profile.d/conda.sh && conda activate $ENV_PREFIX"
echo "Prefix environments may have no bin/activate; jobs/vista/env.sh uses conda.sh."
