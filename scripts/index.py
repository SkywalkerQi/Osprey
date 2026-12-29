"""Train coarse centroids and PQ, compute bias factors and write the SQ8 payload."""
import os
import sys
import time
import json
import numpy as np
import faiss

D, O = sys.argv[1:3]
K1, M = map(int, sys.argv[3:5])
os.makedirs(O, exist_ok=True)
faiss.omp_set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))
CH = 200_000
def fbin(p):
    with open(p, "rb") as f: n, d = (int(v) for v in np.fromfile(f, np.uint32, 2))
    return np.memmap(p, np.float32, "r", offset=8, shape=(n, d))


def chunks(n): return [(s, min(n, s + CH)) for s in range(0, n, CH)]
def kmeans(x, k, seed=0):
    km = faiss.Kmeans(x.shape[1], k, niter=20, seed=seed, max_points_per_centroid=256); km.train(np.ascontiguousarray(x, np.float32)); return km


X, Q = fbin(f"{D}/base.fbin"), np.array(fbin(f"{D}/query.fbin")); n, d = X.shape; nq = len(Q)
if d % M or len(Q) == 0 or Q.shape[1] != d or n < max(256, K1):
    raise ValueError("Invalid vector count or PQ dimensions")
rng0 = np.random.default_rng(0)
print(f"[export {D}] n={n} d={d} nq={nq} k1={K1} M={M}", flush=True)
Q.astype(np.float32).tofile(f"{O}/queries.f32")
gt = np.fromfile(f"{D}/gt.ivecs", np.int32); k = gt[0]; gt = gt.reshape(-1, k + 1)[:, 1:]
if gt.shape != (nq, 100): raise ValueError("Expected 100 ground truth IDs per query")
np.ascontiguousarray(gt[:, :100]).astype(np.int32).tofile(f"{O}/gt.i32")
T = {}

# ------------------------------------------------ ours ------------------------------------------------
t = time.time()
km = kmeans(X[np.sort(rng0.choice(n, min(n, 256 * K1), replace=False))], K1)
asg = np.concatenate([km.index.search(np.ascontiguousarray(X[a:b]), 1)[1].ravel() for a, b in chunks(n)]).astype(np.int32)
T["ours_coarse_kmeans"] = time.time() - t
km.centroids.astype(np.float32).tofile(f"{O}/ours_mu.f32"); asg.tofile(f"{O}/ours_asg.i32")
t = time.time(); pq = faiss.ProductQuantizer(d, M, 8)
pq.train(np.ascontiguousarray(X[np.sort(np.random.default_rng(0).choice(n, min(n, 100_000), replace=False))]))
codes = np.concatenate([pq.compute_codes(np.ascontiguousarray(X[a:b])) for a, b in chunks(n)]); T["ours_pq"] = time.time() - t
faiss.vector_to_array(pq.centroids).astype(np.float32).tofile(f"{O}/ours_pq_cent.f32"); codes.tofile(f"{O}/ours_codes.u8")
t = time.time(); beta = np.empty(n, np.float32); en = np.empty(n, np.float32)
for a, b in chunks(n):
    xa = np.ascontiguousarray(X[a:b]); xh = pq.decode(codes[a:b]); beta[a:b] = np.einsum("ij,ij->i", xa, xh)
    en[a:b] = np.sqrt(np.maximum((xh * xh).sum(1) - beta[a:b] ** 2, 0))
T["ours_beta_e"] = time.time() - t; beta.tofile(f"{O}/ours_beta.f32")
t = time.time(); lo = np.full(d, np.inf, np.float32); hi = np.full(d, -np.inf, np.float32)
for a, b in chunks(n): xa = X[a:b]; lo = np.minimum(lo, xa.min(0)); hi = np.maximum(hi, xa.max(0))
step = np.maximum((hi - lo) / 255, 1e-12).astype(np.float32)
with open(f"{O}/db_sq8.u8", "wb") as f:
    for a, b in chunks(n): np.rint((X[a:b] - lo) / step).clip(0, 255).astype(np.uint8).tofile(f)
T["ours_sq8"] = time.time() - t; lo.astype(np.float32).tofile(f"{O}/sq8_lo.f32"); step.tofile(f"{O}/sq8_step.f32")


# Each cluster will be partitioned into capacity-four columns by columns.py.
if not np.isfinite(beta).all() or beta.min() <= 0 or beta.max() == beta.min():
    raise ValueError("The archived scoring rule needs nonconstant, positive finite bias factors")
with open(f"{O}/meta.txt", "w") as f:
    for k, v in dict(n=n, d=d, nq=nq, k1=K1, M=M, probes=32).items():
        print(k, v, file=f)
with open(f"{O}/index_time.json", "w") as f:
    json.dump(T, f, indent=2)
