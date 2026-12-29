"""Download and preprocess the 18 study datasets.

Sources
  simulations : src/simulate.py (regenerated locally)
  PBMC / COVID / lupus / lung / Crohn / kidney : CZ CELLxGENE Census, release 2025-01-30
  CITE-seq 10k : 10x Genomics pbmc_10k_protein_v3
  CITE-seq Hao : GEO GSE164378

Usage:
  python src/prep_all.py
  python src/prep_all.py --only sim_r1,covid_20
"""
import argparse, json, os, subprocess, sys
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(__file__))
from common import DATA, dataset_dir

HERE = os.path.dirname(__file__)


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def filter_disease(name, keep):
    d = dataset_dir(name)
    obs = pd.read_csv(os.path.join(d, "obs.csv"), index_col=0)
    if "disease" not in obs.columns:
        return
    m = obs.disease.astype(str).isin(keep).values
    if m.all():
        return
    X = sp.load_npz(os.path.join(d, "counts.npz")).tocsr()[m]
    obs = obs.loc[m].copy()
    obs.index = [f"c{i}" for i in range(X.shape[0])]
    sp.save_npz(os.path.join(d, "counts.npz"), X)
    obs.to_csv(os.path.join(d, "obs.csv"))
    meta_p = os.path.join(d, "meta.json")
    meta = json.load(open(meta_p))
    meta["n_cells"] = int(X.shape[0])
    meta["n_batches"] = int(obs.batch.nunique()) if "batch" in obs.columns else meta.get("n_batches")
    meta["kept_disease"] = list(keep)
    json.dump(meta, open(meta_p, "w"), indent=1)
    print(f"  filtered {name} to {keep}: {int(m.sum())} cells", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--census_version", default=None)
    a = ap.parse_args()
    spec = json.load(open(os.path.join(HERE, "datasets.json")))
    census_version = a.census_version or spec["census_version"]
    only = set(a.only.split(",")) if a.only else None
    os.makedirs(DATA, exist_ok=True)
    py = sys.executable
    for ds in spec["datasets"]:
        if only and ds["name"] not in only:
            continue
        name = ds["name"]
        marker = os.path.join(dataset_dir(name), "counts.npz")
        if os.path.exists(marker):
            print("exists", name, flush=True)
            continue
        if ds["kind"] == "sim":
            run([py, os.path.join(HERE, "simulate.py"), "--name", name, "--depth_ratio", str(ds["depth_ratio"]),
                 "--seed", str(ds["seed"]), "--n_cells", str(ds["n_cells"])])
        elif ds["kind"] == "cite":
            run([py, os.path.join(HERE, "prep_cite.py"), "--name", name])
        elif ds["kind"] == "hao":
            run([py, os.path.join(HERE, "prep_hao.py"), "--name", name, "--per_donor", str(ds.get("per_donor", 1250)),
                 "--seed", str(ds.get("seed", 0))])
        elif ds["kind"] == "census":
            cmd = [py, os.path.join(HERE, "prep_census.py"), "--name", name, "--which", ds["which"],
                   "--seed", str(ds["seed"]), "--n_donors", str(ds["n_donors"]), "--per_donor", str(ds["per_donor"]),
                   "--census_version", census_version, "--dataset_id", ds["dataset_id"]]
            if ds.get("balance"):
                cmd += ["--balance", ds["balance"]]
            if ds.get("balance_re"):
                cmd += ["--balance_re", ds["balance_re"]]
            run(cmd)
            if ds.get("keep_disease"):
                filter_disease(name, ds["keep_disease"])
        else:
            raise ValueError(ds["kind"])
    print("prep_all done", flush=True)


if __name__ == "__main__":
    main()
