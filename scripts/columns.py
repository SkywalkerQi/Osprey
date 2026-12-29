"""Partition each coarse cluster by spherical k-means with a hard column capacity.
The slot array maps each column to R corpus rows. Empty slots carry -1.
"""
import sys
import math
import time
import os
import faiss
import numpy as np

faiss.omp_set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))
ds, P = sys.argv[1:3]
R = 4
meta = dict(l.split() for l in open(f"{P}/meta.txt")); n, d, k1 = int(meta["n"]), int(meta["d"]), int(meta["k1"])
X = np.fromfile(f"{ds}/base.fbin", np.float32, offset=8).reshape(n, d)
asg = np.fromfile(f"{P}/ours_asg.i32", np.int32)
order = np.argsort(asg, kind="stable"); bnd = np.searchsorted(asg[order], np.arange(k1 + 1))
slots, cbeg = [], [0]; t0 = time.time()
for c in range(k1):
    ids = np.sort(order[bnd[c]:bnd[c + 1]]); g = max(1, math.ceil(len(ids) / R))
    if g == 1: a = np.zeros(len(ids), np.int64)
    else:
        km = faiss.Kmeans(d, g, niter=10, seed=c, spherical=True, min_points_per_centroid=1, max_points_per_centroid=64); km.train(X[ids])
        Dd, I = km.index.search(X[ids], min(8, g)); load = np.zeros(g, np.int64); a = np.full(len(ids), -1)
        for flat in np.argsort(-Dd, axis=None, kind="stable"):
            p_, r = divmod(flat, Dd.shape[1])
            if a[p_] < 0 and load[I[p_, r]] < R: a[p_] = I[p_, r]; load[I[p_, r]] += 1
        for p_ in np.where(a < 0)[0]:
            free = np.flatnonzero(load < R); a[p_] = free[np.argmax(km.centroids[free] @ X[ids[p_]])]; load[a[p_]] += 1
    for j in range(g):
        m = ids[a == j]; row = np.full(R, -1, np.int32); row[:len(m)] = m; slots.append(row)
    cbeg.append(len(slots))
S = np.array(slots, np.int32); C = len(S)
assert np.array_equal(np.sort(S[S >= 0]), np.arange(n)), "every record exactly once"
S.tofile(f"{P}/v2_R{R}_slot.i32"); np.array(cbeg, np.int32).tofile(f"{P}/v2_R{R}_cbeg.i32")
print(f"[export_columns {ds}] n={n} k1={k1} R={R}: {C} columns ({C * R - n} empty slots), {time.time() - t0:.0f} s")
