# Ospery

Ospery is a C++17 implementation of private top-k vector search and document retrieval for retrieval-augmented generation (RAG). The client selects candidate columns using a bias-corrected product quantization (PQ) index. It privately retrieves quantized embeddings and re-ranks them locally in one online round. A second round retrieves the corresponding documents.

We ran the experiments on Ubuntu 20.04.6 LTS with two Intel Xeon Gold 5218R CPUs at 2.10 GHz and 192 GB of RAM. We used 32 server threads and one client thread. The client and server run in the same process.

## Dependencies

- A C++17 compiler with OpenMP support, such as GCC 11
- CMake 3.16 or later
- [Microsoft SEAL](https://github.com/microsoft/SEAL) 4.3.2 for the standalone SuBPIR document benchmark
- Python 3 for the test, data preparation, and reporting scripts

The vector search and two-round programs use the native BFV and LinPIR implementation in `src/he.h`. The standalone `subpir_seal` program uses SEAL BFV for preprocessing and SEAL's NTT and modular arithmetic routines for online retrieval.

## Build

Run the following commands from the extracted `Ospery/` directory. Adjust `SEAL_DIR` to the directory containing `SEALConfig.cmake` on your machine.

```bash
export OMP_NUM_THREADS=32 OMP_WAIT_POLICY=passive OPENBLAS_NUM_THREADS=1
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++-11 \
  -DSEAL_DIR=/usr/local/lib/cmake/SEAL-4.3
cmake --build build --parallel 4
python3 scripts/smoke.py
```

| Program | Purpose |
|---|---|
| `build/retrieval` | Encrypted vector search with bias correction, including local re-ranking |
| `build/retrieval_no_bias` | The same encrypted search with the PQ correction disabled |
| `build/ospery` | Two-round retrieval with fixed-length, variable-length, or synthetic documents |
| `build/ablation` | Two-round scalability and candidate substitution experiments with synthetic documents |
| `build/quality` | Plaintext accuracy evaluation using the same index and SQ8 records |
| `build/subpir_seal` | Standalone encrypted document retrieval with specified target IDs |

## Command-Line Parameters

The programs accept case-sensitive `key=value` arguments in any order.

```text
./build/retrieval data=<index_dir> [u=40] [R1=4] [K=10] [nq=100] [threads=32] [cthreads=1]
./build/ospery data=<index_dir> [docs=<file>] [dD=1024] [g=2] [u=40] [K=10] [nq=100]
```

| Parameter | Meaning | Default |
|---|---|---|
| `data` | Prepared index directory containing `meta.txt` | Required |
| `nq` | Number of queries in input order, capped at the available count and 1,000 | `100` |
| `u` | Number of embedding columns requested in round 1 | `40` |
| `R1` | Records per embedding column, matching the exported layout | `4` |
| `K` | Number of final results | `10` |
| `probes` | Coarse clusters to search | `0` reads the index setting, normally `32` |
| `cand` | Maximum ranked candidate columns to consider, at least `u` | `400` |
| `a1`, `a2` | SIBF expansion factors for the embedding and document rounds | `1.4` each |
| `g` | Documents per column in round 2 | `2` |
| `dD` | Fixed document length in bytes | `1024` |
| `docs` | Fixed-length document file for `ospery` | `data/docs.u8` if present, otherwise synthetic |
| `docs_var` | Prefix of the variable-length document files for `ospery` | Unset |
| `threads`, `cthreads` | Server and client thread counts | `32`, `1` |
| `rng` | Randomness source for `ospery` and `retrieval` | `os` |
| `bias`, `substitution` | Enable score correction and candidate substitution in `ablation` | `1` each |
| `score` | PQ scoring in `quality`. Use `legacy` for bias correction or `ip` for direct inner products | `legacy` |

**Database size** comes from the number of rows in `base.npy` when you build the index. **Document size** is set by `dD` for fixed-length documents. The standalone SuBPIR benchmark takes `n` and `size` directly.

## Recommended Parameters

The experiments use ring degree `N=4096`, plaintext modulus `p=256`, three SIBF slots per chunk, and 32-byte chunks. The implementation selects the online modulus automatically. The embedding round uses one 30-bit prime for these datasets. The SIFT5M document round uses two 30-bit primes.

| Dataset | Records | Dimensions | Coarse clusters | PQ subspaces | `u` | `R1` | `K` |
|---|---:|---:|---:|---:|---:|---:|---:|
| SIFT1M | 1,000,000 | 128 | 250 | 32 | 40 | 4 | 10 |
| Deep1M | 1,000,000 | 96 | 250 | 32 | 40 | 4 | 10 |
| LAION | 1,000,448 | 512 | 250 | 128 | 48 | 4 | 10 |
| NQ | 2,681,468 | 768 | 205 | 128 | 48 | 4 | 10 |
| MS MARCO Document | 3,213,835 | 768 | 224 | 128 | 48 | 4 | 10 |
| SIFT5M | 5,000,000 | 128 | 250 | 32 | 40 | 4 | 10 |

With `R1=4`, the client retrieves up to 160 embeddings for `u=40` or 192 for `u=48`. The preparation scripts export the four-record layout. Changing `R1` requires a matching layout.

## Datasets
| Dataset | Source | Required files relative to the raw directory |
|---|---|---|
| `sift1m` | [TEXMEX SIFT](http://corpus-texmex.irisa.fr/) | Extract `sift.tar.gz` to obtain `sift/sift_base.fvecs` and `sift/sift_query.fvecs` |
| `deep1m` | [Deep1B](https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/) | Save the first 384,000,008 bytes of `base.1B.fbin` as `base_head.fbin` and `query.public.10K.fbin` as `query.fbin` |
| `laion` | [VIBE LAION CLIP 512](https://huggingface.co/datasets/vector-index-bench/vibe/resolve/main/laion-clip-512-normalized.hdf5) | Save as `laion.hdf5` |
| `nq` | [BEIR Natural Questions](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nq.zip) | Extract `nq/corpus.jsonl`, `nq/queries.jsonl`, and `nq/qrels/test.tsv` |
| `msmarco` | [MS MARCO Document](https://microsoft.github.io/msmarco/Datasets.html) | `msmarco-docs.tsv.gz`, `msmarco-docdev-queries.tsv`, and `msmarco-docdev-qrels.tsv` |
| `sift5m` | [BIGANN](https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann/base.1B.u8bin) | Save the first 640,000,008 bytes, including the header, as `base.first5m.u8bin`. Prepare SIFT1M queries first |


## Run Examples

### Encrypted vector search

Run 10 SIFT1M queries with one server thread and one client thread.

```bash
./build/retrieval data=indexes/sift1m u=40 nq=10 threads=1 cthreads=1 rng=os
```

Run the 32-thread SIFT1M experiment and summarize the online and amortized offline costs.

```bash
mkdir -p runs
./build/retrieval data=indexes/sift1m u=40 R1=4 K=10 probes=32 cand=400 \
  nq=1000 threads=32 cthreads=1 rng=os > runs/sift1m.log
python3 scripts/summarize.py runs/sift1m.log \
  --index-seconds "$(awk '/Index and column export wall seconds/{print $NF}' runs/sift1m.index.log)"
```

Omit `--index-seconds` if the index timing log is unavailable. For the bias ablation, run `./build/retrieval_no_bias` with the same arguments and a different log file.

### Two-round retrieval

Retrieve embeddings and then documents from a file with one 1,024-byte record per database row.

```bash
./build/ospery data=indexes/sift1m docs=data/sift1m/documents.bin dD=1024 \
  u=40 R1=4 K=10 g=2 nq=10 threads=32 cthreads=1 rng=os
```

For variable-length records, replace `docs=... dD=1024` with `docs_var=data/sift1m/documents`. Supply `documents.bin` with concatenated bytes and `documents.off` with `n+1` little-endian uint64 offsets, starting at zero and ending at the file size.

For the two-round scalability experiment, use the synthetic document driver. Keep `docs.u8` out of the index directory. For SIFT5M, change the index and log paths to `sift5m`.

```bash
mkdir -p runs
./build/ablation data=indexes/sift1m u=40 R1=4 K=10 g=2 dD=1024 \
  bias=1 substitution=1 a1=1.4 a2=1.4 nq=1000 threads=32 cthreads=1 \
  rng=os > runs/sift1m-full.log
python3 scripts/two_round.py runs/sift1m-full.log
```

The `ospery` program considers the top K re-ranked IDs and may return fewer documents if a column cannot be decoded. The `ablation` program with `substitution=1` scans further down the ranking to fill missing positions. Set `substitution=0` to evaluate fixed targets.


### Standalone SuBPIR

Run a small encrypted document test without downloading a dataset.

```bash
./build/subpir_seal n=256 K=10 size=1024 g=2 threads=32 cthreads=1 \
  indices=fixtures/selftest.indices
```

The first line of each fixture gives the batch count and K. Each subsequent line lists K distinct zero-based record IDs. For the efficiency sweep, `g` is the nearest power of two to `sqrt(n / (25 * K * size))`, with a minimum of 2. The scalability sweep fixes `g=2` and uses 100 batches per dataset.

```bash
python3 scripts/doc_bench.py efficiency runs/one --only n16384_k10_s1024
python3 scripts/doc_bench.py efficiency runs/efficiency
python3 scripts/doc_bench.py scalability runs/scalability
```

Each command requires a new output directory and writes one log per configuration plus `summary.csv`. The efficiency sweep runs 10 batches per configuration. The scalability sweep measures only the document round.


- Use `rng=os` for measurements. Keep `rng=fixed` for debugging. Check the startup log for `SYNTHETIC` when verifying the document source.
- The programs print result IDs for evaluation. Keep the logs private when working with sensitive inputs. Large runs can require tens of GiB of RAM.
