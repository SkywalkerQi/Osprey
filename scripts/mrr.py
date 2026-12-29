"""Score quality or encrypted top-10 row IDs against MS MARCO Document qrels."""
import argparse
import json
import re
from pathlib import Path
from statistics import mean

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("log", type=Path)
parser.add_argument("qrels", type=Path, help="JSON mapping query rows to corpus rows and relevance grades")
parser.add_argument("--count", type=int, default=1000)
args = parser.parse_args()
labels = json.loads(args.qrels.read_text())
scores = []
for line in args.log.read_text().splitlines():
    if not line.startswith(("QUALITY_Q ", "R1Q ")):
        continue
    qid = int(line.split()[1].split("=")[-1])
    if qid != len(scores) or (line.startswith("R1Q ") and "exact=1 " not in line):
        raise ValueError("Incomplete or out-of-order query log")
    ids = re.search(r"\bids=([\d,]+)", line)[1].rstrip(",").split(",")
    if len(ids) != 10 or len(set(ids)) != 10:
        raise ValueError("Expected ten distinct IDs")
    relevant = labels[str(qid)]
    scores.append(next((1 / rank for rank, doc in enumerate(ids, 1)
                        if relevant.get(doc, 0) > 0), 0.0))
if not scores or len(scores) != args.count:
    raise ValueError(f"Expected {args.count} queries, got {len(scores)}")
print(f"queries={len(scores)} MRR@10={mean(scores):.9f}")
