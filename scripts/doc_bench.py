"""Run SuBPIR document batches and report mean online latency at 100 Mbps, 50 ms RTT."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
from statistics import mean

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("suite", choices=("efficiency", "scalability"))
parser.add_argument("output", type=Path)
parser.add_argument("--binary", type=Path, default=root / "build/subpir_seal")
parser.add_argument("--only", help="Run only the specified point from the chosen suite")
args = parser.parse_args()
os.environ.update(OMP_NUM_THREADS="32", OMP_WAIT_POLICY="passive")
# Workload parameters only. All metrics come from the current execution.
if args.suite == "efficiency":
    workloads = [(2**power, 10, 1024, 2) for power in (14, 16, 18, 20)]
    workloads += [(2**20, k, 1024, g) for k, g in ((1, 8), (4, 4), (16, 2), (64, 2))]
    workloads += [(2**20, 10, size, g) for size, g in ((64, 8), (256, 4), (4096, 2))]
    points = [dict(point=f"n{n}_k{k}_s{size}", n=n, K=k, record_bytes=size, g=g, queries=10)
              for n, k, size, g in workloads]
else:
    points = [dict(point=f"SIFT{m}M", n=m * 1_000_000, K=10, record_bytes=1024, g=2, queries=100)
              for m in (1, 5)]
if args.only:
    points = [point for point in points if point["point"] == args.only]
    if not points:
        parser.error("Unknown benchmark point")
args.output.mkdir(parents=True, exist_ok=False)
with (args.output / "summary.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("point", "queries", "online_MB", "online_s", "latency_s", "offprep_MB", "offprep_server_s", "min_budget_bits", "client_storage_B"))
    for point in points:
        name = point["point"]
        cmd = [args.binary.resolve(), "threads=32", "cthreads=1",
               "indices=" + str(root / "fixtures" / (name + ".indices")),
               f"n={point['n']}", f"K={point['K']}", f"size={point['record_bytes']}",
               f"g={point['g']}", "scope=" + args.suite]
        log = args.output / (name + ".log")
        print("Running", name, flush=True)
        with log.open("w") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
        lines = log.read_text().splitlines()
        setup, = [json.loads(line[6:]) for line in lines if line.startswith("SETUP ")]
        budgets = [int(line.split("=")[-1]) for line in lines if line.startswith("SEAL_NOISE ")]
        rows = [json.loads(line[6:]) for line in lines if line.startswith("QUERY ")]
        if len(budgets) != len(rows) or not budgets or min(budgets) <= 0:
            raise ValueError(f"Check {log} for SEAL budgets")
        if len(rows) != int(point["queries"]) or not all(r["exact"] for r in rows):
            raise ValueError(f"Check {log} for incomplete results")
        payload = mean(r["upload_B"] + r["download_B"] for r in rows)
        comp = mean(r["online_compute_s"] for r in rows)
        token = mean(r["token_upload_B"] + r["token_download_B"] for r in rows)
        storage = sum(setup[k] for k in ("client_key_arrays_B", "public_seed_B", "one_prepared_token_B"))
        writer.writerow((name, len(rows), payload/1e6, comp, comp + payload/12500000 + 0.05,
                         token/1e6, mean(r["token_server_s"] for r in rows), min(budgets), storage))
        stream.flush()
