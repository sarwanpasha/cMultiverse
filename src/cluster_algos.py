"""Clustering algorithms that share the neighbor graph built for each (embedding, k).

Leiden is the original lattice default. Louvain is the second algorithm: it uses the
same resolution parameter, so the existing `res` axis stays meaningful. Scanpy's
Louvain wrapper ignores resolution for flavor='igraph', so Louvain is called through
igraph.community_multilevel, which exposes resolution and matches the Leiden graph.
"""
import numpy as np


def _igraph_from_adata(A):
    import igraph as ig
    conn = A.obsp["connectivities"].tocoo()
    # connectivities are symmetric; keep one undirected edge per pair
    mask = conn.row < conn.col
    edges = list(zip(conn.row[mask].tolist(), conn.col[mask].tolist()))
    g = ig.Graph(n=A.n_obs, edges=edges, directed=False)
    g.es["weight"] = conn.data[mask].astype(float).tolist()
    return g


def cluster_labels(A, algo, resolution, seed):
    """Return int16 labels for one algorithm / resolution / seed."""
    algo = str(algo)
    if algo == "leiden":
        import scanpy as sc
        sc.tl.leiden(A, resolution=float(resolution), flavor="igraph", n_iterations=2,
                     directed=False, random_state=int(seed), key_added="cl")
        return A.obs["cl"].astype(int).to_numpy().astype(np.int16)
    if algo == "louvain":
        import random
        g = _igraph_from_adata(A)
        rng = random.Random(int(seed))
        # igraph draws from Python's random module when no generator is set
        state = random.getstate()
        random.seed(rng.randint(0, 2**31 - 1))
        try:
            part = g.community_multilevel(weights="weight", resolution=float(resolution))
        finally:
            random.setstate(state)
        lab = np.asarray(part.membership, dtype=np.int16)
        return lab
    raise ValueError(f"unknown clustering algorithm: {algo}")
