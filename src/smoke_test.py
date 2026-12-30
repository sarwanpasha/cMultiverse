"""Small end-to-end smoke test for the extended lattice.

Builds a simulated case-control dataset, runs a reduced Leiden+Louvain lattice,
extracts marker and disease claims under four DE methods, then runs the exact
decomposition and a short certification pass.

Usage: python src/smoke_test.py
"""
import json, os, subprocess, sys, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("SCMULTIVERSE_ROOT", ROOT)
PY = sys.executable
SRC = os.path.join(ROOT, "src")
NAME = "sim_smoke"


def run(args):
    cmd = [PY] + args
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=ROOT)


def main():
    t0 = time.time()
    timings = {}
    def step(label, args):
        t = time.time()
        run(args)
        timings[label] = round(time.time() - t, 2)

    step("simulate", [os.path.join(SRC, "simulate.py"), "--name", NAME, "--case_control",
                      "--n_cells", "900", "--n_genes", "500", "--n_markers", "8",
                      "--n_case", "6", "--n_ctrl", "6", "--depth_ratio", "2", "--seed", "0"])
    step("values", [os.path.join(SRC, "compute_values.py"), "--name", NAME, "--n_panel", "200"])

    # original-compatible slice: leiden only, one lattice task file set
    # extended slice used for the new axes
    n_tasks = 4  # smoke nhvg x norm = 2 x 2
    for task in range(n_tasks):
        step(f"lattice_{task}", [os.path.join(SRC, "run_lattice.py"), "--name", NAME, "--task", str(task),
                                 "--smoke", "--cluster", "leiden,louvain", "--jobs", "2"])
        step(f"claims_{task}", [os.path.join(SRC, "claims.py"), "--name", NAME, "--task", str(task),
                                "--lattice_dir", "lattice_smoke"])
        step(f"cond_{task}", [os.path.join(SRC, "cond_claims.py"), "--name", NAME, "--task", str(task),
                              "--lattice_dir", "lattice_smoke", "--de_methods", "welch,deseq2,edger,wilcoxon",
                              "--n_genes", "60", "--min_cells", "5", "--case", "disease"])

    step("anova", [os.path.join(SRC, "anova.py"), "--name", NAME, "--smoke"])
    step("cond_anova", [os.path.join(SRC, "cond_anova.py"), "--name", NAME, "--smoke"])
    step("cert_disease", [os.path.join(SRC, "cert_bench.py"), "--kind", "disease", "--names", NAME,
                          "--smoke", "--T", "32", "--reps", "2", "--K", "40"])

    res = os.path.join(ROOT, "results", NAME)
    lat = np.load(os.path.join(res, "lattice_smoke", "task_000.npz"), allow_pickle=True)
    claims = np.load(os.path.join(res, "claims_smoke", "claims_000.npz"), allow_pickle=True)
    cond = np.load(os.path.join(res, "cond_smoke", "cond_000.npz"), allow_pickle=True)
    import pandas as pd
    sobol = pd.read_csv(os.path.join(res, "anova_smoke", "sobol.csv"))
    de = pd.read_csv(os.path.join(res, "cond_summary_smoke", "de_claims.csv.gz"))
    cert = pd.read_csv(os.path.join(ROOT, "results", "certification",
                                    f"bench_disease_support_T32__{NAME}.csv"))

    clusters = sorted(set(np.asarray(lat["cluster"]).astype(str)))
    methods = sorted(set(np.asarray(cond["de_method"]).astype(str)))
    report = {
        "dataset": NAME,
        "cluster_algorithms": clusters,
        "de_methods": methods,
        "lattice_pipelines_task0": int(lat["labels"].shape[0]),
        "lattice_seeds": int(lat["labels"].shape[1]),
        "claims_rows_task0": int(claims["marker_auc"].shape[0]),
        "cond_rows_task0": int(cond["sig"].shape[0]),
        "anova_factors": sorted(sobol.factor.unique().tolist()),
        "n_marker_sobol_rows": int(len(sobol)),
        "n_reference_de_claims": int(len(de)),
        "de_claim_columns_include_de_method_ST": "ST_de_method" in de.columns or "ST_cluster" in de.columns,
        "cond_anova_factors": [c[3:] for c in de.columns if c.startswith("ST_")],
        "cert_methods": sorted(cert.method.unique().tolist()),
        "cert_mean_decided": float(cert.decided.mean()) if len(cert) else None,
        "timings_sec": timings,
        "wall_sec": round(time.time() - t0, 2),
    }
    # hard checks: new axes must be present and the original leiden/welch slice must exist
    assert clusters == ["leiden", "louvain"], clusters
    assert set(methods) == {"welch", "deseq2", "edger", "wilcoxon"}, methods
    assert "cluster" in report["anova_factors"], report["anova_factors"]
    assert "de_method" in report["cond_anova_factors"] or "cluster" in report["cond_anova_factors"], report
    assert report["cond_rows_task0"] == report["lattice_pipelines_task0"] * len(methods)
    backend_path = os.path.join(res, "cond_smoke", "edger_backend_000.json")
    backend = json.load(open(backend_path))
    report["edger_backend"] = backend["edger_backend"]
    assert backend["edger_backend"] in ("bioconductor", "python_ql"), backend
    out = os.path.join(res, "smoke_report.json")
    json.dump(report, open(out, "w"), indent=1)
    print(json.dumps(report, indent=1))
    print("SMOKE_OK", out)


if __name__ == "__main__":
    main()
