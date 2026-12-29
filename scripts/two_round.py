"""Check a completed ablation log and summarize ID-only and joint online averages."""
import argparse
import json
from pathlib import Path
from statistics import mean

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("log", type=Path)
args = parser.parse_args()

def fields(line):
    return dict(item.split("=", 1) for item in line.split()[1:] if "=" in item)

lines = args.log.read_text().splitlines()
setup, = [fields(line) for line in lines if line.startswith("ABLATION_SETUP ")]
rows = [fields(line) for line in lines if line.startswith("ABLATION_Q ")]
if not any(line.startswith("correctness : ALL EXACT") for line in lines):
    raise ValueError("Log is incomplete or validation failed")
if not rows or len(rows) != int(setup["nq"]):
    raise ValueError("Unexpected number of queries")
for i, r in enumerate(rows):
    if int(r["query"]) != i or r["exact"] != "1":
        raise ValueError(f"Invalid query {i}")
    if any(float(r[a]) > float(r[b]) for a, b in
           [("noise1", "bound1"), ("noise2", "bound2"), ("lin_noise", "lin_bound")]):
        raise ValueError(f"Check noise at query {i}")
    if (r["complete"] == "1") != (int(r["returned"]) == int(setup["K"])):
        raise ValueError(f"Completion mismatch at query {i}")

def avg(*names):
    return mean(sum(float(r[k]) for k in names) for r in rows)

id_mb = avg("r1_up_B", "r1_down_B") / 1e6
doc_mb = avg("r2_up_B", "r2_down_B") / 1e6
id_s = avg("r1_comp_s") + id_mb / 12.5 + 0.05
doc_s = avg("r2_comp_s") + doc_mb / 12.5 + 0.05
print(json.dumps(dict(queries=len(rows), completion=avg("complete"),
                      recall10_ID=avg("embedding_recall10"), recall10_full=avg("recall10"),
                      ID_MB=id_mb, doc_MB=doc_mb, online_MB=id_mb + doc_mb,
                      ID_latency_s=id_s, doc_latency_s=doc_s, full_latency_s=id_s + doc_s,
                      shared_offprep_s=avg("token_client_s", "token_server_s"),
                      shared_offprep_MB=avg("token_up_B", "token_down_B") / 1e6), indent=2))
