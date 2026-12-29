"""Run native self-tests and two independent SEAL document batches without a dataset."""
from pathlib import Path
import json
import os
import subprocess

root = Path(__file__).resolve().parents[1]
os.environ.update(OMP_WAIT_POLICY="passive", OMP_NUM_THREADS="32")
common = ["threads=32", "cthreads=1"]
subprocess.run([root / "build/ospery", "selftest", *common], check=True)
test = subprocess.run([root / "build/subpir_seal", *common, "n=256", "K=10", "size=1024", "g=2",
                       "indices=" + str(root / "fixtures/selftest.indices")],
                      stdout=subprocess.PIPE, text=True)
print(test.stdout, end="")
test.check_returncode()
rows = [json.loads(line[6:]) for line in test.stdout.splitlines() if line.startswith("QUERY ")]
budgets = [int(line.split("=")[-1]) for line in test.stdout.splitlines() if line.startswith("SEAL_NOISE ")]
if len(budgets) != 2 or min(budgets) <= 0:
    raise RuntimeError("SEAL noise check failed")
if [r["query"] for r in rows] != [0, 1] or not all(
        r["exact"] and r["noise_bits"] < r["noise_bound_bits"]
        for r in rows):
    raise RuntimeError("SEAL smoke test failed")
print("SEAL document test passed")
