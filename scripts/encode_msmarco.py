"""Encode MS MARCO Document dev and map judged document IDs to corpus rows."""
import gzip
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModel, AutoTokenizer

folder = Path("data/msmarco")
raw = folder / "raw"
model_dir = "data/models/tas-b"
tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
model = AutoModel.from_pretrained(model_dir, local_files_only=True, torch_dtype=torch.float32,
                                  attn_implementation="sdpa").eval().cpu()


@torch.inference_mode()
def encode(texts):
    # Sort by truncated token length within each chunk, then scatter back to corpus order.
    inputs = tokenizer(texts, truncation=True, max_length=512, padding=False)
    order = np.argsort([-len(ids) for ids in inputs["input_ids"]], kind="stable")
    result = np.empty((len(texts), 768), np.float32)
    for start in range(0, len(order), 32):
        rows = order[start:start + 32]
        batch = tokenizer.pad({k: [v[i] for i in rows] for k, v in inputs.items()},
                              padding=True, return_tensors="pt")
        with sdpa_kernel(SDPBackend.MATH):
            result[rows] = model(**batch).last_hidden_state[:, 0].numpy()
    if not np.isfinite(result).all():
        raise ValueError("Non-finite embedding")
    return result


def documents():
    with gzip.open(raw / "msmarco-docs.tsv.gz", "rt", encoding="utf-8") as f:
        for line in f:
            doc, url, title, body = line.rstrip("\r\n").split("\t", 3)
            yield doc, f"{title}. {body}" if title else body


queries = dict(line.split("\t", 1) for line in (raw / "msmarco-docdev-queries.tsv").read_text().splitlines())
judged = {}
for line in (raw / "msmarco-docdev-qrels.tsv").read_text().splitlines():
    q, _, doc, grade = line.split()
    if int(grade) > 0:
        judged.setdefault(q, {})[doc] = int(grade)
chosen = sorted(queries.keys() & judged.keys())[:1000]
if len(chosen) != 1000:
    raise ValueError("Incomplete dev set")
needed = {doc for q in chosen for doc in judged[q]}
indices = {}
np.save(folder / "query.npy", encode([queries[q] for q in chosen]))
(folder / "query_ids.txt").write_text("\n".join(chosen) + "\n")
temp = folder / "base.npy.partial"
base = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(3213835, 768))
source = documents()
offset = 0
while True:
    chunk = list(islice(source, 1024))
    if not chunk:
        break
    for row, (doc, _) in enumerate(chunk, offset):
        if doc in needed:
            indices[doc] = row
    base[offset:offset + len(chunk)] = encode([text for _, text in chunk])
    offset += len(chunk)
    print(offset, flush=True)
if offset != len(base) or indices.keys() != needed:
    raise ValueError("Check the Document collection and qrels")
base.flush()
labels = {i: {indices[doc]: grade for doc, grade in judged[q].items()} for i, q in enumerate(chosen)}
(folder / "qrels.json").write_text(json.dumps(labels))
temp.replace(folder / "base.npy")
