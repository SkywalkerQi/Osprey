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

The smoke test runs without a dataset. Look for `SELFTEST PASSED` and `SEAL document test passed`. Allow several GiB of free memory.

To build only the native programs on a machine without SEAL, use this alternative.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOSPERY_SEAL=OFF
cmake --build build --parallel 4
./build/ospery selftest threads=32 cthreads=1
```

The build uses `-O3 -march=native`. Compile on the target machine. The `--parallel 4` option controls compilation jobs. Set the runtime thread counts with `threads` and `cthreads`.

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

If you already have an index, skip to [Run Examples](#run-examples). If you have row-aligned float32 arrays `base.npy` and `query.npy`, skip the raw data conversion and build the index directly.

Install the Python dependencies used for vector preparation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy==1.24.4 faiss-cpu==1.8.0.post1 h5py==3.11.0
```

Place each dataset under `data/<dataset>/raw/` using the lowercase dataset name below.

| Dataset | Source | Required files relative to the raw directory |
|---|---|---|
| `sift1m` | [TEXMEX SIFT](http://corpus-texmex.irisa.fr/) | Extract `sift.tar.gz` to obtain `sift/sift_base.fvecs` and `sift/sift_query.fvecs` |
| `deep1m` | [Deep1B](https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/) | Save the first 384,000,008 bytes of `base.1B.fbin` as `base_head.fbin` and `query.public.10K.fbin` as `query.fbin` |
| `laion` | [VIBE LAION CLIP 512](https://huggingface.co/datasets/vector-index-bench/vibe/resolve/main/laion-clip-512-normalized.hdf5) | Save as `laion.hdf5` |
| `nq` | [BEIR Natural Questions](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nq.zip) | Extract `nq/corpus.jsonl`, `nq/queries.jsonl`, and `nq/qrels/test.tsv` |
| `msmarco` | [MS MARCO Document](https://microsoft.github.io/msmarco/Datasets.html) | `msmarco-docs.tsv.gz`, `msmarco-docdev-queries.tsv`, and `msmarco-docdev-qrels.tsv` |
| `sift5m` | [BIGANN](https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann/base.1B.u8bin) | Save the first 640,000,008 bytes, including the header, as `base.first5m.u8bin`. Prepare SIFT1M queries first |

For SIFT1M, Deep1M, LAION, or SIFT5M, run the converter for the selected dataset.

```bash
python3 scripts/make_vectors.py sift1m
```

For NQ and MS MARCO, place the [TAS-B model and tokenizer](https://huggingface.co/sentence-transformers/msmarco-distilbert-base-tas-b) in `data/models/tas-b/`. The MS MARCO experiment used revision `b12d9352e776979147078a8975a4885042984fd1`. Run only the encoder for the dataset you need.

```bash
python3 -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install pandas==2.0.3 transformers==4.46.3 tokenizers==0.20.3
python3 scripts/encode_nq.py nq
python3 scripts/encode_msmarco.py
```

Both encoders use FP32 CLS embeddings on the CPU. NQ uses maximum query and document lengths of 64 and 256 tokens. MS MARCO uses 512 tokens for both, the math SDPA backend, and the first 1,000 positively judged dev queries in lexicographic query ID order.

Build an index in a new output directory. The script L2-normalizes the vectors, computes exact nearest neighbors, trains the coarse centroids and PQ codebooks, and exports the bias factors, SQ8 records, and column layout.

```bash
mkdir -p runs
python3 scripts/prepare.py sift1m data/sift1m indexes/sift1m > runs/sift1m.index.log
```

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

### MS MARCO Document

Evaluate the top-10 rankings against the official relevance judgments. The reported accuracy uses 1,000 queries. The encrypted timing sample covers the first 297 queries.

```bash
mkdir -p runs
./build/quality data=indexes/msmarco score=legacy u=48 nq=1000 \
  threads=1 cthreads=1 > runs/ms-quality.log
python3 scripts/mrr.py runs/ms-quality.log data/msmarco/qrels.json

./build/retrieval data=indexes/msmarco u=48 nq=297 threads=32 cthreads=1 \
  rng=os > runs/ms-encrypted.log
python3 scripts/mrr.py runs/ms-encrypted.log data/msmarco/qrels.json --count 297
```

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

## Environment Variables

| Variable | Meaning | Recommended value |
|---|---|---|
| `OMP_NUM_THREADS` | OpenMP default and Faiss index preparation threads | `32` |
| `OMP_WAIT_POLICY` | Waiting policy for idle OpenMP workers | `passive` |
| `OPENBLAS_NUM_THREADS` | Threads per OpenBLAS operation | `1` |
| `BS` | CPU batch size for the NQ encoder | `128` |
| `LIMIT` | NQ corpus limit for debugging, retaining judged passages | `0` for the full corpus |

```bash
export OMP_NUM_THREADS=32 OMP_WAIT_POLICY=passive OPENBLAS_NUM_THREADS=1
```

Set these variables before preparing the index or running the examples. The C++ programs set server and client thread counts separately at runtime.

## Output Fields

Times are in seconds. Communication uses decimal MB (1 MB = 1,000,000 bytes). Fields ending in `_B` count bytes.

| Field | Meaning |
|---|---|
| `R1_SETUP` | Database layout, setup time, client index, and preprocessing payload sizes |
| `R1Q` / `R1_RESULT` | Per-query measurements and the encrypted vector search summary |
| `recall10` | Recall@10 against exact vector neighbors. Use `mrr.py` for MS MARCO MRR@10 |
| `step1` / `rerank` | Local candidate selection and SQ8 re-ranking |
| `lin_cli` / `lin_srv` / `lin_dec` | Per-query offline preparation for secret encryption, server evaluation, and client decryption |
| `r1_cli` / `r1_srv` | Client and server computation in the embedding round |
| `critical` | Online computation, excluding query-independent preprocessing |
| `up_B` / `down_B` | Online request and response payloads |
| `exact` / `complete` | Correct recovery of returned records and delivery of all K requested results, respectively |
| `ABLATION_Q` | Per-query embedding and document costs, including separate `r1_comp_s` and `r2_comp_s` |
| `SEAL_NOISE` | Remaining BFV noise budget in bits for the standalone SEAL benchmark |
| `latency_s` | Modeled latency at 100 Mbps with a 50 ms round-trip time |

## Notes

- The vector search summary uses median online computation. The standalone document benchmark uses batch means. Modeled latency equals online computation plus the total online bytes divided by 12,500,000 plus 0.05 seconds per online round.
- Amortized offline cost equals one-time setup divided by 1,000 plus mean per-query preparation. In the joint two-round program, both rounds share one fresh secret and one LinPIR preparation per query.
- Use `rng=os` for measurements. Keep `rng=fixed` for debugging. Check the startup log for `SYNTHETIC` when verifying the document source.
- The programs print result IDs for evaluation. Keep the logs private when working with sensitive inputs. Large runs can require tens of GiB of RAM.
