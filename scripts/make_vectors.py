"""Convert a downloaded vector dataset to data/<ds>/base.npy + query.npy (float32, not yet normalized).

usage: make_vectors.py sift1m|deep1m|laion|sift5m
"""
import sys, os, json
import numpy as np

ds = sys.argv[1]; D = f"data/{ds}"; R = f"{D}/raw"; NQ = 1000


def fvecs(p):
    a = np.fromfile(p, dtype=np.int32); dim = a[0]
    return a.reshape(-1, dim + 1)[:, 1:].view(np.float32)


def fbin(p, n=None):
    with open(p, "rb") as f:
        N, d = np.fromfile(f, np.uint32, 2); N = int(N) if n is None else n
        return np.fromfile(f, np.float32, N * int(d)).reshape(N, int(d))


if ds == "sift1m":
    X, Q = fvecs(f"{R}/sift/sift_base.fvecs"), fvecs(f"{R}/sift/sift_query.fvecs")[:NQ]
    meta = dict(source="INRIA TEXMEX ANN_SIFT1M", crop="none (full 1M)")
elif ds == "sift5m":
    # Keep the public SIFT1M query order and recompute neighbors on the 5M corpus.
    X = np.memmap(f"{R}/base.first5m.u8bin", dtype=np.uint8, mode="r",
                  offset=8, shape=(5_000_000, 128))
    Q = np.load("data/sift1m/query.npy")[:NQ]
    meta = dict(source="BIGANN first 5M with SIFT1M queries")
elif ds == "deep1m":
    X, Q = fbin(f"{R}/base_head.fbin", 1_000_000), fbin(f"{R}/query.fbin")[:NQ]
    meta = dict(source="Deep1B (Yandex), first 1M base vectors + public queries", crop="none (standard Deep1M = first 1M of Deep1B)")
elif ds == "laion":
    import h5py
    with h5py.File(f"{R}/laion.hdf5", "r") as h:
        X, Q = h["train"][:], h["test"][:]
    meta = dict(source="VIBE laion-clip-512-normalized (CLIP ViT-B/32 image embeddings, text queries)", crop="none (full 1,000,448)")
else:
    sys.exit(f"unknown dataset {ds}")
np.save(f"{D}/base.npy", np.ascontiguousarray(X, np.float32)); np.save(f"{D}/query.npy", np.ascontiguousarray(Q, np.float32))
meta.update(n=int(X.shape[0]), d=int(X.shape[1]), nq=int(len(Q)), base_GB=X.shape[0] * X.shape[1] * 4 / 1e9)
json.dump(meta, open(f"{D}/meta.json", "w"), indent=1)
print("[vectors]", ds, meta)
