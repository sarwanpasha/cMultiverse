# scMultiverse

Exhaustive pipeline multiverses for single-cell RNA-seq: run every combination of a set of analysis choices, record the conclusions each pipeline reaches, decompose how each choice drives those conclusions, and certify whether a given conclusion is robust.

The GitHub repository is named `cMultiverse`. The project name used in this documentation is **scMultiverse**.

## Requirements

Python 3.10 or newer. The full study is targeted at TACC Vista Grace-Grace nodes (`gg`: aarch64, 144 cores, about 237 GB RAM). The same code also runs on a Linux workstation.

Vista setup (Miniforge aarch64, conda environment on `$SCRATCH`):

```bash
bash jobs/vista/setup_env.sh
# Python only:
INSTALL_R_EDGER=0 bash jobs/vista/setup_env.sh
```

The Python prefix is `$SCRATCH/scmultiverse-env`. Prefix environments may have no `bin/activate`; `jobs/vista/env.sh` activates them with `$SCRATCH/miniforge3/etc/profile.d/conda.sh`. R and edgeR are installed separately in `$SCRATCH/scmultiverse-renv` because they do not solve into the Python environment on aarch64.

Local setup:

```bash
python3 -m venv env && source env/bin/activate
pip install -r requirements.txt
# optional, only for the scVI batch-correction option
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install scvi-tools
```

Set the working directory (inputs go to `data/`, outputs to `results/`):

```bash
export SCMULTIVERSE_ROOT=$PWD
# optional overrides; defaults are $SCMULTIVERSE_ROOT/data and $SCMULTIVERSE_ROOT/results
# export SCM_DATA=/path/to/data
# export SCM_RESULTS=/path/to/results
```

On Vista, durable data and results belong on `$WORK/scMultiverse`. `$SCRATCH` (`/scratch/11592/sali4` for this allocation path) is appropriate for the conda environment and temporary files, but files unused for about 10 days can be purged. `$WORK` is the Lustre filesystem and should not hold the live conda environment.

## Pipeline lattice

Each pipeline is one choice per step (defined in `src/common.py`):

| Step | Options |
|---|---|
| Highly variable genes | 500, 1000, 2000, 4000, 8000 |
| Normalization | log1p-CP10k, log1p-median, acosh VST, log1p with poscounts size factors, analytic Pearson residuals |
| Principal components | 10, 20, 30, 50, 100 |
| Batch / covariate correction | none, ComBat, Harmony, per-batch scaling, covariate regression (optional: scVI) |
| Nearest neighbors | 10, 15, 30, 50, 100, 200 |
| Clustering resolution | 0.2, 0.5, 0.8, 1.2, 2.0 |
| Clustering algorithm | leiden (default), louvain |
| Disease DE method | welch (default), deseq2, edger, wilcoxon |

The original lattice is Leiden only and the Welch test only: 18,750 pipelines per multi-batch dataset, each clustered with two seeds. Passing `--cluster leiden,louvain` doubles the partitions. The neighbor graph is built once and reused by both algorithms. Disease-claim DE methods reuse the cached partitions and the matched-population pseudobulk counts, so adding the DE axis does not rerun clustering.

A one-level clustering or DE axis is omitted from the ANOVA, so a Leiden-only, Welch-only run reproduces the original 6-factor decomposition.

### DE method choices

- `welch`: the original donor pseudobulk log2-CPM Welch t-test.
- `deseq2`: PyDESeq2 on donor pseudobulk counts. This is a pure-Python DESeq2 implementation and installs on aarch64.
- `edger`: Bioconductor edgeR quasi-likelihood via `Rscript` when R and edgeR are installed. Otherwise a Python TMM plus quasi-likelihood negative-binomial test is used and should be treated as an edgeR-style fallback, not as Bioconductor edgeR.
- `wilcoxon`: cell-level Mann-Whitney on log1p CP10k values inside the matched cluster. MAST was not added because it is R-only and awkward to maintain on Vista ARM nodes.

## Datasets

`python src/prep_all.py` builds all 18 datasets listed in `src/datasets.json`.

| Datasets | Source |
|---|---|
| 5 simulations (`sim_r1`, `sim_r2`, `sim_r2b`, `sim_r4`, `sim_r4b`) | `src/simulate.py`, depth ratios 1, 2, 4, with a second seed for ratios 2 and 4 |
| PBMC subsamples | Stephenson et al. 2021, CELLxGENE dataset `c7775e88-49bf-4ba2-a03b-93f00447c958`, healthy donors, census 2025-01-30 |
| Lung atlas | Sikkema et al. 2023 HLCA core, `066943a2-fdac-4b29-b348-40cede398e4e` |
| CITE-seq 10k | 10x `pbmc_10k_protein_v3` |
| CITE-seq Hao | GEO GSE164378, 3' kit |
| COVID-19 10+10 and 20+20 | Stephenson et al. 2021, COVID-19 vs normal |
| Lupus | Perez et al. 2022, `218acb0f-9f2f-4f76-b90b-15a4b7c7f629` |
| Crohn's TI immune | Kong et al. 2023, `a37f857c-779f-464e-9310-3db43a1811e7` |
| Kidney | Lake et al. 2023 integrated atlas, `0b75c598-0893-4216-afe8-5414cab7739d`, CKD vs normal |

The manuscript did not record every original CELLxGENE id. These are the public deposits that match the stated sources. Change `src/datasets.json` if a different object was used.

## Workflow

| Step | Script | What it does |
|---|---|---|
| 1. Data | `prep_all.py` or the individual `prep_*.py` / `simulate.py` scripts | Build one dataset under `data/<name>/` |
| 2. Values | `compute_values.py` | Per-normalization values and within-gene ranks for a gene panel |
| 3. Lattice | `run_lattice.py` | All pipelines sharing one (HVG, normalization) prefix |
| 4. Claims | `claims.py` | Partition, recovery and matched-population marker claims |
| 5. Decomposition | `anova.py` | Exact Sobol indices on the full factorial |
| 6. Theory checks | `theory_check.py`, `theory_general.py` | Rank-theory checks |
| 7. Ground truth | `ground_truth.py`, `stat_bench.py` | Marker accuracy |
| 8. Designs | `design_bench.py` | Sampling designs against the exhaustive indices |
| 9. Fragility | `claims_universe.py`, `fragility_model.py` | Predict claim support from one analysis |
| 10. Disease claims | `cond_claims.py`, `cond_anova.py`, `boot_ref.py`, `cond_fragility.py` | Composition and DE claims, including the DE-method axis |
| 11. Certification | `cert_bench.py`, `summarize_cert.py` | Anytime-valid certification |

Original lattice, one task:

```bash
python src/run_lattice.py --name pbmc_s0 --task 0 --jobs 8
python src/claims.py --name pbmc_s0 --task 0
```

Extended lattice:

```bash
python src/run_lattice.py --name covid_40 --task 0 --jobs 8 --cluster leiden,louvain
python src/cond_claims.py --name covid_40 --task 0 --de_methods welch,deseq2,edger,wilcoxon
```

Smoke test:

```bash
python src/smoke_test.py
```

## Vista rerun

After `jobs/vista/setup_env.sh` and with the repository on `$WORK/scMultiverse`:

```bash
export SCMULTIVERSE_ROOT=$WORK/scMultiverse
export ALLOCATION=<Vista project code>   # only if you have more than one project
bash jobs/vista/submit_study.sh
# resume selected datasets against an existing prep job:
# PREP_JOB=<id> DATASETS="crohn kidney_40" bash jobs/vista/submit_study.sh
```

One dataset can also be run directly:

```bash
sbatch -A "$ALLOCATION" jobs/vista/dataset_node.sbatch covid_40 disease
```

Each submitted job requests one exclusive `gg` node (`-N 1 -n 1`). Vista does not accept `--mem` or `--gres`, and a node is charged even if some cores are idle, so lattice, claims and disease-claim tasks are packed onto the 144 cores. The `gh` GPU partition is not used: this pipeline is CPU-bound, and GH200 nodes have fewer CPU cores and less host memory.

## Compute estimate for a from-scratch Vista rerun

These numbers are extrapolations from timings on a 4-core x86 cloud VM, not from Vista itself. Grace per-core speed will differ.

Measured on that VM:

- One full lattice task, 2,000 cells, Leiden+Louvain, 4 worker processes: 362 s for 1,500 partitions.
- The matching disease-claim task, 1,500 partitions, 4 DE methods, 200 genes: 2,416 s, serial within the task.

Scaling assumptions: lattice time grows about 4× from 2,000 to 10,000 cells; a 36-core Vista task is about 2× faster than the 4-core measurement; disease-claim time grows about 8× when the gene panel grows from 200 to about 4,000 and cells grow to 10,000. Four lattice tasks, or six disease-claim tasks, run at once on one 144-core node. Peak memory per lattice task should stay well below the 237 GB node memory if concurrency stays at 4.

| Stage | gg node-hours |
|---|---|
| Prep of 18 datasets | 2–6 |
| Extended lattice, 18 datasets | about 40 |
| Marker claims, ANOVA, theory | about 15 |
| Disease claims, 5 cohorts, 4 DE methods | about 110 |
| Total | about 170–180 |

At the current `gg` charge of 0.33 SU per node-hour, that is roughly 60 SU, plus the 15-minute minimum charge on short jobs. The launcher submits 19 jobs, inside the 20-job running limit and the 40-job submit limit.

Disease-claim jobs are the ones most likely to approach the 48 h wall clock. If that happens, split `cond_claims` across two chained node jobs.

Risks that affect both runtime and interpretation:

- PyDESeq2 and edgeR need enough donors. The Crohn's cohort has 8 controls; dispersion estimates and independent filtering are unstable there.
- With few donors, a failed DE fit is stored as a non-claim rather than imputed.
- The Python edgeR path is a fallback. Install Bioconductor edgeR on Vista before the full rerun if the published comparison should use the R implementation.
- Wilcoxon treats cells as replicates and will call more genes significant than the donor-level tests.
- `$SCRATCH` can purge files after about 10 days; keep `data/` and `results/` on `$WORK`.

## Outputs

All outputs are written under `results/<dataset>/`: `lattice/` (partitions), `claims/` (claims per pipeline), `anova/` (Sobol indices), `theory/`, `ground_truth/`, `fragility/`, `cond*/` and `results/certification/`.

## License

MIT
