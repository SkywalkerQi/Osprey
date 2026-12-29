"""L2-normalize base.npy + query.npy, write base.fbin / query.fbin (header uint32 n,d) and the
exact cosine top-100 ground truth gt.ivecs. Streams the base in chunks, so RAM stays ~ a few GB even for 27 GB bases.

usage: normalize.py <directory>
"""
import sys, json, time
import numpy as np

D = sys.argv[1]
ds = D
CH = 200_000
TOP = 100
t0 = time.time()
Xm = np.load(f"{D}/base.npy", mmap_mode="r"); n, d = Xm.shape
if n < TOP: raise ValueError("At least 100 base vectors are needed")
Q = np.load(f"{D}/query.npy").astype(np.float32); Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-12
nq = len(Q)
bestS = np.full((nq, TOP), -np.inf, np.float32); bestI = np.zeros((nq, TOP), np.int64)
with open(f"{D}/base.fbin", "wb") as f:
    np.array([n, d], np.uint32).tofile(f)
    for s in range(0, n, CH):
        x = np.asarray(Xm[s:s + CH], np.float32); x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
        x.tofile(f)
        S = Q @ x.T                                                       # nq x chunk
        k = min(TOP, S.shape[1]); part = np.argpartition(-S, k - 1, axis=1)[:, :k]
        cS = np.concatenate([bestS, np.take_along_axis(S, part, 1)], 1); cI = np.concatenate([bestI, part + s], 1)
        o = np.argsort(-cS, axis=1)[:, :TOP]
        bestS, bestI = np.take_along_axis(cS, o, 1), np.take_along_axis(cI, o, 1)
        print(f"  {min(n, s + CH)}/{n}", flush=True) if (s // CH) % 10 == 0 else None
with open(f"{D}/query.fbin", "wb") as f:
    np.array(Q.shape, np.uint32).tofile(f); Q.tofile(f)
with open(f"{D}/gt.ivecs", "wb") as f:
    np.hstack([np.full((nq, 1), TOP, np.int32), bestI.astype(np.int32)]).tofile(f)
info = dict(n=int(n), d=int(d), nq=int(nq), base_GB=n * d * 4 / 1e9, metric="cosine (L2-normalized)", prep_s=time.time() - t0)
json.dump(info, open(f"{D}/prep.json", "w"), indent=1)
print("[prep]", ds, info)
