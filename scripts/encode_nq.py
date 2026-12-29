"""Encode the BEIR NQ corpus and judged queries with the original CPU TAS-B settings."""
import sys, json, time, os
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModel

ds = sys.argv[1]; D = f"data/{ds}"; R = f"{D}/raw"; LIMIT = int(os.environ.get("LIMIT", 0))
dev = torch.device("cpu")
BS = int(os.environ.get("BS", 512 if dev.type == "cuda" else 128))
tok = AutoTokenizer.from_pretrained("data/models/tas-b")
model = AutoModel.from_pretrained("data/models/tas-b").to(dev).eval()
print(f"[encode] {ds} on {dev}, batch {BS}", flush=True)


@torch.no_grad()
def encode(texts, max_len, out):
    order = np.argsort([-len(t) for t in texts], kind="stable")          # length-sorted batches
    t0 = time.time(); nb = (len(texts) + BS - 1) // BS
    for b in range(nb):
        idx = np.sort(order[b * BS:(b + 1) * BS])
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            h = model(**enc).last_hidden_state[:, 0]
        out[idx] = h.float().cpu().numpy()
        if b % max(1, 100_000 // BS) == 0 or b == nb - 1:
            done = min(len(texts), (b + 1) * BS); el = time.time() - t0
            print(f"  {done}/{len(texts)}  {done / el:.0f}/s  eta {(len(texts) - done) / max(done / el, 1e-9) / 60:.0f} min", flush=True)


if ds == "nq":
    corpus = pd.read_json(f"{R}/nq/corpus.jsonl", lines=True, dtype={"_id": str})
    texts = (corpus.title.fillna("") + " " + corpus.text.fillna("")).str.strip().tolist()
    pids = corpus._id.astype(str).to_numpy(); del corpus
    qr = pd.read_csv(f"{R}/nq/qrels/test.tsv", sep="\t", dtype={"query-id": str, "corpus-id": str})
    qs = pd.read_json(f"{R}/nq/queries.jsonl", lines=True, dtype={"_id": str})
    qs = qs[qs._id.isin(set(qr["query-id"]))].reset_index(drop=True)
    qids, qt = qs._id.tolist(), qs.text.tolist()
    judged = [(qi, c, int(g)) for qi, q in enumerate(qids) for c, g in zip(qr.loc[qr["query-id"] == q, "corpus-id"], qr.loc[qr["query-id"] == q, "score"]) if g > 0]
    max_len = 256
    meta = dict(source="BEIR nq (full corpus) + test qrels", max_len=max_len)
else:
    sys.exit(f"unknown text dataset {ds}")

if LIMIT:   # testing only: judged passages + first LIMIT others
    jset = set(c for _, c, _ in judged); keep = [i for i, p in enumerate(pids) if p in jset or i < LIMIT]
    texts = [texts[i] for i in keep]; pids = pids[keep]; meta["crop"] = f"TEST LIMIT={LIMIT}"
else:
    meta["crop"] = "none (full corpus)"
row = pd.Series(np.arange(len(pids)), index=pids)
qrels = {}
for qi, c, g in judged:
    if c in row.index: qrels.setdefault(qi, {})[int(row[c])] = g
print(f"[encode] {ds}: {len(texts)} passages, {len(qt)} queries, {sum(len(v) for v in qrels.values())} judged pairs", flush=True)

t = time.time()
Q = np.zeros((len(qt), 768), np.float32); encode(qt, 64, Q)
X = np.lib.format.open_memmap(f"{D}/base.npy.tmp", mode="w+", dtype=np.float32, shape=(len(texts), 768))
encode(texts, max_len, X); X.flush(); del X
os.replace(f"{D}/base.npy.tmp", f"{D}/base.npy"); np.save(f"{D}/query.npy", Q)
json.dump({str(k): {str(a): b for a, b in v.items()} for k, v in qrels.items()}, open(f"{D}/qrels.json", "w"))
meta.update(model="msmarco-distilbert-base-tas-b CLS", device=str(dev), n=len(texts), d=768, nq=len(Q),
            encode_s=time.time() - t, base_GB=len(texts) * 768 * 4 / 1e9)
json.dump(meta, open(f"{D}/meta.json", "w"), indent=1)
print("[encode] DONE", meta, flush=True)
