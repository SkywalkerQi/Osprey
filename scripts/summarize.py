"""Recover embedding-only online medians and per-query OffPrep means from a completed log."""
import argparse
import json
import re
from pathlib import Path
from statistics import mean, median

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("log", type=Path)
parser.add_argument("--index-seconds", type=float, help="One-time measured index construction including column export")
args = parser.parse_args()

def fields(line):
    return {k: float(v) for k, v in re.findall(r"(\w+)=([0-9.]+)", line) if k != "ids"}

lines = args.log.read_text().splitlines()
setup, = [fields(l) for l in lines if l.startswith("R1_SETUP ")]
summary, = [fields(l) for l in lines if l.startswith("R1_RESULT ")]
rows = [fields(l) for l in lines if l.startswith("R1Q ")]
if len(rows) != summary["queries"] or not all(q["exact"] and q["noise"] < q["bound"] for q in rows):
    raise ValueError("Check query count, correctness and noise")
online = median(q["critical"] for q in rows)
payload = summary["up_B"] + summary["down_B"]
recurring = mean(q["lin_cli"] + q["lin_srv"] + q["lin_dec"] for q in rows)
fixed_bytes = sum(setup[k] for k in ("client_index_B", "client_slot_mapping_B", "evaluation_keys_B"))
token_bytes = setup["lin_up_B"] + setup["lin_down_B"]
# Compact client state includes two beta range endpoints, BFV secret and pending query secret.
storage = sum(setup[k] for k in ("client_index_B", "client_slot_mapping_B", "hint_token_B"))
report = dict(client_material_B=int(storage + 8 + 2 * setup["N"]),
              queries=len(rows), vector_recall10=summary["recall10"], online_median_s=online,
              online_MB=payload/1e6, latency_s=online+payload/12500000+0.05,
              protocol_setup_s=setup["offline_s"], offprep_mean_s=recurring,
              offprep_MB=token_bytes/1e6, offline_amortized_MB=(fixed_bytes/1000+token_bytes)/1e6)
if args.index_seconds is not None:
    report["offline_amortized_s"] = (args.index_seconds+setup["offline_s"])/1000+recurring
print(json.dumps(report, indent=2))
