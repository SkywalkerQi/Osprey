"""Build a portable index from row-aligned base.npy and query.npy files."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

# Profile values come from the measured meta.txt files.
profiles = {
    "sift1m": (250, 32), "deep1m": (250, 32), "sift5m": (250, 32),
    "laion": (250, 128), "nq": (205, 128), "msmarco": (224, 128),
}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dataset", choices=profiles)
parser.add_argument("vectors", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
src = Path(__file__).resolve().parent
work = args.output.resolve()
work.mkdir(parents=True, exist_ok=False)
vectors = work / "vectors"
vectors.mkdir()
for name in ("base.npy", "query.npy"):
    (vectors / name).symlink_to((args.vectors / name).resolve(strict=True))
os.environ.setdefault("OMP_NUM_THREADS", "32")

def run(script, *params):
    subprocess.run([sys.executable, src / script, *map(str, params)], check=True)

run("normalize.py", vectors)
start = time.perf_counter()
run("index.py", vectors, work, *profiles[args.dataset])
run("columns.py", vectors, work)
print("Index and column export wall seconds:", time.perf_counter() - start)
