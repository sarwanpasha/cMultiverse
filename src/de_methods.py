"""Differential-expression tests for disease claims.

All methods return, for each gene, a signed statistic, a two-sided p-value and a
log2 fold-change. Pseudobulk methods operate on donor-level counts after matching
a pipeline cluster to a reference population. Wilcoxon is cell-level and uses
log1p counts-per-10k, treating cells as replicates (the usual, anti-conservative
practice this axis is meant to measure).

edgeR quasi-likelihood is run with Bioconductor edgeR through Rscript when that
stack is installed. Otherwise a Python quasi-likelihood negative-binomial test
with TMM normalization is used and recorded as such. DESeq2 uses PyDESeq2, which
is pure Python and installs on aarch64. MAST is omitted: it is R-only and painful
on Vista's Grace nodes.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy import stats


def bh(p):
    p = np.where(np.isfinite(p), p, 1.0)
    n = len(p)
    o = np.argsort(p)
    q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1.0)


def welch(x1, x0):
    m1, m0 = np.nanmean(x1, 0), np.nanmean(x0, 0)
    v1, v0 = np.nanvar(x1, 0, ddof=1), np.nanvar(x0, 0, ddof=1)
    n1, n0 = np.sum(~np.isnan(x1), 0), np.sum(~np.isnan(x0), 0)
    se = np.sqrt(v1 / n1 + v0 / n0)
    t = (m1 - m0) / se
    df = se ** 4 / ((v1 / n1) ** 2 / np.maximum(n1 - 1, 1) + (v0 / n0) ** 2 / np.maximum(n0 - 1, 1))
    p = 2 * stats.t.sf(np.abs(t), df)
    return t, p, m1 - m0


def welch_logcpm(counts, libsize, case, ctrl):
    """Original disease-claim test: donor log2 CPM, Welch t, case minus control."""
    cpm = np.log2(counts / np.maximum(libsize, 1)[:, None] * 1e6 + 1.0)
    cpm = cpm.astype(np.float64)
    t, p, lf = welch(cpm[case], cpm[ctrl])
    return t, p, lf


def _as_int_counts(counts):
    x = np.asarray(counts, dtype=np.float64)
    x = np.maximum(np.rint(x), 0.0)
    return x


def deseq2_pseudobulk(counts, case, ctrl, n_cpus=1):
    """PyDESeq2 Wald test on donor pseudobulk counts. counts: donors x genes."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    counts = _as_int_counts(counts)
    keep_s = np.asarray(case) | np.asarray(ctrl)
    counts = counts[keep_s]
    cond = np.where(np.asarray(case)[keep_s], "case", "ctrl")
    gene_ok = counts.sum(0) >= 10
    G = counts.shape[1]
    stat = np.full(G, np.nan)
    p = np.ones(G)
    lfc = np.full(G, np.nan)
    if gene_ok.sum() < 2 or (cond == "case").sum() < 2 or (cond == "ctrl").sum() < 2:
        return stat, p, lfc
    sub = counts[:, gene_ok]
    cols = [f"g{i}" for i in range(sub.shape[1])]
    df = pd.DataFrame(sub, columns=cols)
    meta = pd.DataFrame({"condition": cond}, index=df.index)
    # independent filtering needs several replicates; small cohorts still get Wald p-values
    min_rep = 3 if min((cond == "case").sum(), (cond == "ctrl").sum()) < 7 else 7
    try:
        dds = DeseqDataSet(counts=df, metadata=meta, design="~condition",
                           min_replicates=min_rep, n_cpus=n_cpus, quiet=True, low_memory=True)
        dds.deseq2()
        ds = DeseqStats(dds, contrast=["condition", "case", "ctrl"], quiet=True, n_cpus=n_cpus)
        ds.summary()
        res = ds.results_df
        idx = np.where(gene_ok)[0]
        stat[idx] = res["stat"].to_numpy()
        p[idx] = np.where(np.isfinite(res["pvalue"].to_numpy()), res["pvalue"].to_numpy(), 1.0)
        lfc[idx] = res["log2FoldChange"].to_numpy()
    except Exception:
        # leave NaN / p=1 so a failed fit does not support a claim
        pass
    return stat, p, lfc


def _tmm_factors(counts):
    """TMM normalization factors (Robinson & Oshlack), samples x genes input as samples x genes."""
    x = np.asarray(counts, dtype=np.float64)
    lib = x.sum(1)
    lib[lib <= 0] = 1.0
    ref = np.argmax(lib)
    f = np.ones(x.shape[0])
    for i in range(x.shape[0]):
        if i == ref:
            continue
        obs = x[i]
        refc = x[ref]
        ok = (obs > 0) & (refc > 0)
        if ok.sum() < 5:
            continue
        m = np.log2((obs[ok] / lib[i]) / (refc[ok] / lib[ref]))
        a = 0.5 * np.log2((obs[ok] / lib[i]) * (refc[ok] / lib[ref]))
        # trim 30% of M and 5% of A
        m_lo, m_hi = np.quantile(m, [0.3, 0.7])
        a_lo, a_hi = np.quantile(a, [0.05, 0.95])
        keep = (m >= m_lo) & (m <= m_hi) & (a >= a_lo) & (a <= a_hi)
        if keep.sum() < 3:
            keep = np.ones_like(m, dtype=bool)
        w = (lib[i] - obs[ok]) / (lib[i] * obs[ok]) + (lib[ref] - refc[ok]) / (lib[ref] * refc[ok])
        w = 1.0 / np.maximum(w, 1e-12)
        f[i] = 2 ** (np.sum(w[keep] * m[keep]) / np.sum(w[keep]))
    f = f / np.exp(np.mean(np.log(np.maximum(f, 1e-12))))
    return f


def edger_python_ql(counts, case, ctrl):
    """Python edgeR-style quasi-likelihood test: TMM, NB GLM, QL F-test.

    This is a compact reimplementation used when Bioconductor edgeR is not
    available (typical on a laptop smoke test). Vista setup installs edgeR.
    """
    counts = _as_int_counts(counts)
    keep_s = np.asarray(case) | np.asarray(ctrl)
    y = counts[keep_s]
    grp = np.asarray(case)[keep_s].astype(np.float64)  # 1 = case
    G = y.shape[1]
    stat = np.full(G, np.nan)
    p = np.ones(G)
    lfc = np.full(G, np.nan)
    if y.shape[0] < 4 or grp.sum() < 2 or (1 - grp).sum() < 2:
        return stat, p, lfc
    nf = _tmm_factors(y)
    lib = y.sum(1) * nf
    lib[lib <= 0] = 1.0
    # common dispersion from residual deviance of a null NB with gene means
    # gene-wise: log mu = log lib + b0 + b1 * case
    X = np.column_stack([np.ones(len(grp)), grp])
    # moderate gene-wise dispersions toward a common value
    disp = np.full(G, 0.1)
    for g in range(G):
        yg = y[:, g]
        if yg.sum() < 10:
            continue
        mu0 = lib * (yg.sum() / lib.sum())
        # Pearson dispersion
        pear = np.sum((yg - mu0) ** 2 / np.maximum(mu0, 1e-8)) / max(len(yg) - 1, 1)
        disp[g] = max(pear - 1.0, 1e-4) / max(np.mean(mu0), 1e-8) * np.mean(mu0)  # rough
        # convert Pearson chi2/df to NB dispersion: Var = mu + disp mu^2 => disp = (pear-1)/mean(mu) approximately if pear is chi2
        disp[g] = max((pear - 1.0) / max(np.mean(mu0), 1e-6), 1e-4)
    common = float(np.median(disp[np.isfinite(disp)])) if np.isfinite(disp).any() else 0.1
    disp = 0.5 * disp + 0.5 * common  # shrink toward common
    df_resid = max(len(grp) - 2, 1)
    ql = np.ones(G)
    beta = np.zeros((G, 2))
    for g in range(G):
        yg = y[:, g]
        if yg.sum() < 10:
            continue
        # IRLS for NB log-linear model
        b = np.array([np.log(max(yg.mean(), 1e-3)) - np.log(lib.mean()), 0.0])
        for _ in range(25):
            eta = np.log(lib) + X @ b
            mu = np.exp(np.clip(eta, -20, 20))
            v = mu + disp[g] * mu * mu
            w = mu * mu / np.maximum(v, 1e-12)  # dmu/deta = mu, weight = mu^2 / v
            z = (X @ b) + (yg - mu) / np.maximum(mu, 1e-12)
            WX = X * w[:, None]
            try:
                b_new = np.linalg.solve(X.T @ WX, X.T @ (w * z))
            except np.linalg.LinAlgError:
                break
            if np.max(np.abs(b_new - b)) < 1e-6:
                b = b_new
                break
            b = b_new
        beta[g] = b
        eta = np.log(lib) + X @ b
        mu = np.exp(np.clip(eta, -20, 20))
        v = mu + disp[g] * mu * mu
        ql[g] = np.sum((yg - mu) ** 2 / np.maximum(v, 1e-12)) / df_resid
    # squeeze QL dispersions toward the mean (edgeR-like empirical Bayes, light)
    ql_mean = float(np.median(ql[np.isfinite(ql)])) if np.isfinite(ql).any() else 1.0
    ql_s = (ql + 2.0 * ql_mean) / 3.0
    for g in range(G):
        if y[:, g].sum() < 10:
            continue
        # Wald-like t using QL-adjusted SE of the case coefficient
        yg = y[:, g]
        eta = np.log(lib) + X @ beta[g]
        mu = np.exp(np.clip(eta, -20, 20))
        v = (mu + disp[g] * mu * mu) * max(ql_s[g], 1e-6)
        w = mu * mu / np.maximum(v, 1e-12)
        WX = X * w[:, None]
        try:
            cov = np.linalg.inv(X.T @ WX)
        except np.linalg.LinAlgError:
            continue
        se = np.sqrt(max(cov[1, 1], 1e-18))
        t = beta[g, 1] / se
        # QL F with residual df; two-sided p from F = t^2
        p[g] = float(stats.f.sf(t * t, 1, df_resid))
        stat[g] = t
        lfc[g] = beta[g, 1] / np.log(2.0)
    return stat, p, lfc


def _r_edger_available():
    if shutil.which("Rscript") is None:
        return False
    try:
        r = subprocess.run(["Rscript", "-e", "suppressPackageStartupMessages(library(edgeR)); cat('ok')"],
                           capture_output=True, text=True, timeout=60)
        return r.returncode == 0 and "ok" in r.stdout
    except Exception:
        return False


_EDGER_R = None
_EDGER_BACKEND = None
_EDGER_WARNED = False


def edger_backend():
    """Return the edgeR backend selected for this process: bioconductor, python_ql, or None."""
    return _EDGER_BACKEND


def select_edger_backend():
    """Choose the edgeR backend once and record it, even if no population is tested."""
    global _EDGER_R, _EDGER_BACKEND
    if _EDGER_BACKEND is not None:
        return _EDGER_BACKEND
    if _EDGER_R is None:
        _EDGER_R = _r_edger_available()
    if _EDGER_R:
        _EDGER_BACKEND = "bioconductor"
    else:
        _warn_edger_fallback("Rscript or library(edgeR) not available")
    return _EDGER_BACKEND


def _warn_edger_fallback(reason):
    global _EDGER_WARNED, _EDGER_BACKEND
    _EDGER_BACKEND = "python_ql"
    if not _EDGER_WARNED:
        print("WARNING: Bioconductor edgeR is unavailable or failed (" + reason +
              "); using the Python edgeR-style quasi-likelihood fallback.",
              file=sys.stderr, flush=True)
        _EDGER_WARNED = True


def edger_r_ql(counts, case, ctrl):
    counts = _as_int_counts(counts)
    keep_s = np.asarray(case) | np.asarray(ctrl)
    y = counts[keep_s].T  # genes x samples
    grp = np.where(np.asarray(case)[keep_s], "case", "ctrl")
    G = y.shape[0]
    stat = np.full(G, np.nan)
    p = np.ones(G)
    lfc = np.full(G, np.nan)
    with tempfile.TemporaryDirectory() as td:
        cpath = os.path.join(td, "counts.csv")
        gpath = os.path.join(td, "group.csv")
        opath = os.path.join(td, "out.csv")
        pd.DataFrame(y).to_csv(cpath, index=False, header=False)
        pd.Series(grp).to_csv(gpath, index=False, header=False)
        rscript = os.path.join(os.path.dirname(__file__), "edger_ql.R")
        r = subprocess.run(["Rscript", rscript, cpath, gpath, opath], capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(opath):
            raise RuntimeError(r.stderr[-2000:] if r.stderr else "edgeR failed")
        out = pd.read_csv(opath)
        stat[:] = out["stat"].to_numpy()
        p[:] = np.where(np.isfinite(out["pvalue"].to_numpy()), out["pvalue"].to_numpy(), 1.0)
        lfc[:] = out["logFC"].to_numpy()
    return stat, p, lfc


def edger_ql(counts, case, ctrl):
    global _EDGER_R, _EDGER_BACKEND
    if _EDGER_R is None:
        _EDGER_R = _r_edger_available()
        if not _EDGER_R:
            _warn_edger_fallback("Rscript or library(edgeR) not available")
    if _EDGER_R:
        try:
            out = edger_r_ql(counts, case, ctrl)
            _EDGER_BACKEND = "bioconductor"
            return out
        except Exception as exc:
            _EDGER_R = False
            _warn_edger_fallback(str(exc).splitlines()[-1] if str(exc) else "edgeR call failed")
    return edger_python_ql(counts, case, ctrl)


def wilcoxon_cells(values, mask, case_cells, ctrl_cells, min_cells=10):
    """Cell-level Mann-Whitney on log-normalized values inside the matched cluster.

    values: cells x genes. Direction is the sign of the mean difference (case - ctrl).
    """
    m = np.asarray(mask, dtype=bool)
    c1 = m & np.asarray(case_cells, dtype=bool)
    c0 = m & np.asarray(ctrl_cells, dtype=bool)
    G = values.shape[1]
    stat = np.full(G, np.nan)
    p = np.ones(G)
    lfc = np.full(G, np.nan)
    n1, n0 = int(c1.sum()), int(c0.sum())
    if n1 < min_cells or n0 < min_cells:
        return stat, p, lfc
    X1 = np.asarray(values[c1], dtype=np.float64)
    X0 = np.asarray(values[c0], dtype=np.float64)
    # rank-sum via concatenated ranks, vectorized over genes
    X = np.vstack([X1, X0])
    ranks = stats.rankdata(X, axis=0, method="average")
    r1 = ranks[:n1].sum(0)
    u = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n0 / 2.0
    # tie correction
    # sigma^2 = n1 n0 / 12 * ((n+1) - tie term)
    n = n1 + n0
    # approximate normal p-value; adequate for lattice screening
    # compute tie term per gene
    sigma = np.empty(G)
    for g in range(G):
        _, counts = np.unique(X[:, g], return_counts=True)
        tie = np.sum(counts ** 3 - counts)
        sigma[g] = np.sqrt(n1 * n0 / 12.0 * ((n + 1) - tie / (n * (n - 1))))
    sigma = np.maximum(sigma, 1e-12)
    z = (u - mu) / sigma
    # continuity correction toward the mean
    z = np.sign(u - mu) * np.maximum(np.abs(u - mu) - 0.5, 0.0) / sigma
    p = 2 * stats.norm.sf(np.abs(z))
    mean_diff = X1.mean(0) - X0.mean(0)
    # log1p-CP10k difference converted to an approximate log2 fold change
    lfc = mean_diff / np.log(2.0)
    stat = np.sign(mean_diff) * np.abs(z)
    # if means are equal, keep the rank direction
    stat = np.where(mean_diff == 0, z, stat)
    return stat, p, lfc


def run_de(method, *, counts, libsize, case_donors, ctrl_donors, cell_values=None,
           cell_mask=None, case_cells=None, ctrl_cells=None, min_cells=10):
    method = str(method)
    if method == "welch":
        return welch_logcpm(counts, libsize, case_donors, ctrl_donors)
    if method == "deseq2":
        return deseq2_pseudobulk(counts, case_donors, ctrl_donors)
    if method == "edger":
        return edger_ql(counts, case_donors, ctrl_donors)
    if method == "wilcoxon":
        return wilcoxon_cells(cell_values, cell_mask, case_cells, ctrl_cells, min_cells=min_cells)
    raise ValueError(method)
