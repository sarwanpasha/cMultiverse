"""Disease claims for every pipeline of one lattice task (clustering seed 0).
Clusters are matched to the reference populations by best Jaccard.
  composition claim : population c changes in disease (Welch t on donor-level logit fraction)
  DE claim          : gene g differs case vs control within population c
DE method is a lattice axis. Matching and donor pseudobulk counts are computed once per
pipeline and reused by every method, so adding DE methods does not rerun clustering.
Usage: python cond_claims.py --name pbmc_covid --task 3 [--de_methods welch,deseq2,edger,wilcoxon]
"""
import argparse, os, sys, json, glob, hashlib
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import RES, load_counts, parse_csv_list, DE_METHODS_DEFAULT, factor_array
from de_methods import welch, bh, run_de, edger_backend, select_edger_backend

ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--task", type=int, required=True)
ap.add_argument("--n_genes", type=int, default=100000); ap.add_argument("--ref", default="default")
ap.add_argument("--case", default=None, help="disease label for cases (default: COVID-19 if present, else the non-normal label)")
ap.add_argument("--dsub", type=int, default=0, help="use only this many donors per group (power analysis)"); ap.add_argument("--min_cells", type=int, default=10)
ap.add_argument("--lattice_dir", default="lattice")
ap.add_argument("--de_methods", default="welch", help="comma-separated: welch,deseq2,edger,wilcoxon")
ap.add_argument("--fdr", type=float, default=0.1)
a = ap.parse_args()
methods = parse_csv_list(a.de_methods, DE_METHODS_DEFAULT)
if "edger" in methods:
    select_edger_backend()
rdir = os.path.join(RES, a.name)
X, obs, genes, meta = load_counts(a.name)
pz = np.load(os.path.join(rdir, "values", "panel.npz"), allow_pickle=True)
det = 1 - pz["zero_frac"]; gsel = pz["panel"][np.argsort(-det)[:a.n_genes]]; gnames = genes[gsel]
Xc = X[:, gsel].toarray().astype(np.float32); Ltot = np.asarray(X.sum(1)).ravel().astype(np.float64); N = Xc.shape[0]
# log1p CP10k for the cell-level Wilcoxon axis
lib = np.maximum(Ltot, 1.0)
Xlog = np.log1p(Xc * (1e4 / lib)[:, None]).astype(np.float32)
donors = obs.batch.astype(str).values; dis = obs.disease.astype(str).values
D = sorted(set(donors)); dmap = {d: i for i, d in enumerate(D)}; di = np.array([dmap[d] for d in donors])
dlab = np.array([pd.Series(dis[di == i]).value_counts().index[0] for i in range(len(D))])
case = a.case or ("COVID-19" if (dlab == "COVID-19").any() else [x for x in pd.unique(dlab) if x != "normal"][0])
cov = dlab == case; hea = dlab == "normal"
if a.dsub:
    rs = np.random.default_rng(100 + a.dsub)
    keepc = rs.choice(np.where(cov)[0], a.dsub, replace=False); keeph = rs.choice(np.where(hea)[0], a.dsub, replace=False)
    cov = np.isin(np.arange(len(dlab)), keepc); hea = np.isin(np.arange(len(dlab)), keeph)
Dh = np.zeros((len(D), N), np.float32); Dh[di, np.arange(N)] = 1
dcount = Dh.sum(1)
case_cells = np.isin(di, np.where(cov)[0]); ctrl_cells = np.isin(di, np.where(hea)[0])

files = sorted(glob.glob(os.path.join(rdir, a.lattice_dir, "task_*.npz")))
ref_batch = "harmony" if meta.get("n_batches", 1) > 1 else "none"
tref = None
for f in files:
    z = np.load(f, allow_pickle=True)
    if int(z["nhvg"][0]) == 2000 and str(z["norm"][0]) == "log1p_cp10k": tref = dict(z); break
if tref is None:
    # smoke / reduced lattices: use the first available task as the reference source
    tref = dict(np.load(files[0], allow_pickle=True))

def _cluster_mask(t):
    cl = factor_array(t, "cluster", len(t["nhvg"]), "leiden")
    return np.asarray(cl).astype(str) == "leiden"

def ref_labels(ref):
    """Reference populations: default / alt_k30r12 / pearson clustering, or the authors' cell-type annotation."""
    if ref == "author":
        return pd.Categorical(obs.cell_type.astype(str)).codes.astype(int)
    t = tref; nc, k, r = 30, 15, 0.8
    # reduced lattices may not contain the published reference coordinates
    if 2000 not in set(np.asarray(t["nhvg"]).tolist()):
        nc = int(np.max(t["ncomp"])); k = int(np.min(t["k"])); r = float(np.min(t["res"].astype(float)))
    if ref == "alt_k30r12": k, r = 30, 1.2
    if ref == "pearson":
        for f in files:
            z = np.load(f, allow_pickle=True)
            if int(z["nhvg"][0]) == 2000 and str(z["norm"][0]) == "pearson": t = dict(z); break
    m = (t["ncomp"] == nc) & (t["batch"] == ref_batch) & (t["k"] == k) & np.isclose(t["res"].astype(float), r) & _cluster_mask(t)
    if not m.any():
        m = (t["ncomp"] == t["ncomp"][0]) & (t["batch"] == t["batch"][0]) & (t["k"] == t["k"][0]) & _cluster_mask(t)
    return t["labels"][np.where(m)[0][0], 0].astype(int)
lab_ref = ref_labels(a.ref)
sizes = np.bincount(lab_ref); C = [c for c in range(len(sizes)) if sizes[c] >= 20]
if not C:
    C = [c for c in range(len(sizes)) if sizes[c] >= 5]
cm = np.stack([lab_ref == c for c in C]).astype(np.float32); csz = cm.sum(1)

def match_and_pseudobulk(lab):
    """Match populations and build donor pseudobulk once. DE methods reuse this cache."""
    k2 = int(lab.max()) + 1; oh = np.zeros((k2, N), np.float32); oh[lab, np.arange(N)] = 1
    inter = cm @ oh.T; J = inter / (csz[:, None] + oh.sum(1)[None, :] - inter); b = J.argmax(1)
    pops = []
    comp = np.full(len(C), np.nan, np.float32)
    for ci in range(len(C)):
        mask = (lab == b[ci])
        nd = Dh @ mask.astype(np.float32)
        frac = (nd + 0.5) / (dcount + 1); lg = np.log(frac / (1 - frac))
        comp[ci] = welch(lg[cov][:, None], lg[hea][:, None])[0][0]
        Sx = (Dh * mask.astype(np.float32)[None, :]) @ Xc
        Ld = (Dh * mask.astype(np.float32)[None, :]) @ Ltot
        pops.append(dict(mask=mask, nd=nd, counts=Sx, lib=Ld, match=int(b[ci])))
    return pops, comp, J.max(1)

def claims_for_method(pops, method):
    T = np.full((len(C), len(gnames)), np.nan, np.float32); S = np.zeros((len(C), len(gnames)), np.int8)
    LF = np.full((len(C), len(gnames)), np.nan, np.float32)
    for ci, pop in enumerate(pops):
        ok = pop["nd"] >= a.min_cells
        if method != "wilcoxon" and (ok[cov].sum() < 3 or ok[hea].sum() < 3):
            continue
        case_d = cov & ok; ctrl_d = hea & ok
        key = hashlib.sha1(pop["mask"].tobytes() + method.encode()).hexdigest()
        if key in DE_CACHE:
            t, p, lf = DE_CACHE[key]
        else:
            t, p, lf = run_de(method, counts=pop["counts"], libsize=pop["lib"], case_donors=case_d, ctrl_donors=ctrl_d,
                              cell_values=Xlog, cell_mask=pop["mask"], case_cells=case_cells, ctrl_cells=ctrl_cells,
                              min_cells=a.min_cells)
            DE_CACHE[key] = (t, p, lf)
        q = bh(p)
        T[ci], LF[ci] = t, lf; S[ci] = np.sign(np.nan_to_num(t)) * (q < a.fdr)
    return T, S, LF

DE_CACHE = {}
lat_path = os.path.join(rdir, a.lattice_dir, f"task_{a.task:03d}.npz")
if not os.path.exists(lat_path):
    lat_path = files[a.task]
lat = dict(np.load(lat_path, allow_pickle=True)); P = lat["labels"].shape[0]
cluster = factor_array(lat, "cluster", P, "leiden")
# one output row per (pipeline, DE method); composition is repeated because it does not depend on the DE test
Ts, Ss, LFs, Cs, Js, rows_cluster, rows_de = [], [], [], [], [], [], []
factor_rows = {f: [] for f in ["nhvg", "norm", "ncomp", "batch", "k", "res"]}
for p in range(P):
    pops, comp, J = match_and_pseudobulk(lat["labels"][p, 0].astype(int))
    for method in methods:
        T, S, LF = claims_for_method(pops, method)
        Ts.append(T.astype(np.float16)); Ss.append(S); LFs.append(LF.astype(np.float16)); Cs.append(comp); Js.append(J)
        rows_cluster.append(str(cluster[p])); rows_de.append(method)
        for f in factor_rows:
            factor_rows[f].append(lat[f][p])
    if p % 20 == 0: print("pipeline", p, "/", P, "methods", len(methods), "cache", len(DE_CACHE), flush=True)
od = os.path.join(rdir, "cond" + ("" if a.ref == "default" else "_" + a.ref) + (f"_d{a.dsub}" if a.dsub else "")
                  + ("" if a.lattice_dir == "lattice" else "_" + a.lattice_dir.replace("lattice", "").strip("_")))
# smoke/quick lattice dirs map to matching cond dirs
if a.lattice_dir != "lattice":
    od = os.path.join(rdir, a.lattice_dir.replace("lattice", "cond") + ("" if a.ref == "default" else "_" + a.ref) + (f"_d{a.dsub}" if a.dsub else ""))
os.makedirs(od, exist_ok=True)
np.savez_compressed(os.path.join(od, f"cond_{a.task:03d}.npz"), t=np.stack(Ts), sig=np.stack(Ss), lfc=np.stack(LFs),
    comp=np.stack(Cs), jac=np.stack(Js),
    nhvg=np.array(factor_rows["nhvg"]), norm=np.array(factor_rows["norm"]), ncomp=np.array(factor_rows["ncomp"]),
    batch=np.array(factor_rows["batch"]), k=np.array(factor_rows["k"]), res=np.array(factor_rows["res"]),
    cluster=np.array(rows_cluster), de_method=np.array(rows_de),
    genes=gnames, clusters=np.array(C),
    cluster_label=np.array([pd.Series(obs.cell_type.values[lab_ref == c]).value_counts().index[0] for c in C]),
    edger_backend=np.array(edger_backend() or ("not_used" if "edger" not in methods else "unknown")))
backend = edger_backend() or ("not_used" if "edger" not in methods else "unknown")
with open(os.path.join(od, f"edger_backend_{a.task:03d}.json"), "w") as fh:
    json.dump({"task": a.task, "edger_backend": backend, "methods": methods}, fh)
print("done", a.task, "donors case/control", int(cov.sum()), int(hea.sum()), "methods", methods, "edger_backend", backend)
