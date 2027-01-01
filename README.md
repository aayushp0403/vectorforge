# VectorForge

A vector search engine written from scratch in C++20, with Python bindings and a semantic document search application. The core uses no vector-search libraries. FAISS is used only as a benchmark baseline.

Design, algorithms and analysis: [DESIGN.md](DESIGN.md)

## Demo video

[Demo Video (<= 10 min)](TODO_ADD_PUBLIC_VIDEO_LINK)

## Features
- Flat (exact), HNSW, IVF-Flat, SQ8 and IVF-PQ indexes
- L2, inner product and cosine metrics
- AVX2/FMA kernels with scalar fallback
- Multithreaded batch search
- Binary save/load and memory-mapped raw vectors
- Metadata filtering for Flat, HNSW and IVF-Flat
- Dynamic insert and tombstone deletion on all five indexes
- pybind11 bindings
- Command-line and local web search application
- Interactive 2D visualizer for HNSW and IVF-Flat search

## Repository layout
```text
include/vectorforge/   C++ core (header-only)
python/                bindings, smoke test, search app, visualizer, comparison and plot scripts
tests/                 CTest programs
benchmarks/            C++ benchmarks, result CSVs, plots
```

## Example usage

### C++
```cpp
#include <vector>

#include "vectorforge/bitset.hpp"
#include "vectorforge/hnsw_index.hpp"
#include "vectorforge/serialization.hpp"

int main() {
    using namespace vectorforge;

    HnswIndex index(4, Metric::Cosine);
    index.add(std::vector<float>{1, 0, 0, 0});
    index.add(std::vector<float>{0, 1, 0, 0});
    index.add(std::vector<float>{1, 1, 0, 0});

    const std::vector<float> query{1, 0.2f, 0, 0};
    const auto nearest = index.search(query, 2, 64);

    save_index(index, "example.idx");
    HnswIndex loaded(4, Metric::Cosine);
    load_index(loaded, "example.idx");

    Bitset allowed(loaded.size());
    allowed.set(1);
    allowed.set(2);
    const auto filtered = loaded.search_filtered(query, 2, 64, allowed);

    loaded.remove(1);
    const std::size_t remaining = loaded.active_size();

    return nearest.size() == 2 && filtered.size() == 2 && remaining == 2 ? 0 : 1;
}
```

### Python
Build the extension first, then add `python/` to `PYTHONPATH`.

```python
import numpy as np
import vectorforge as vf

data = np.random.default_rng(0).random((1000, 32), dtype=np.float32)
queries = data[:5]

index = vf.HnswIndex(32, "cosine")
index.add(data)
distances, ids = index.search(queries, 10, ef_search=64)

index.save("example.idx")
loaded = vf.HnswIndex(32, "cosine")
loaded.load("example.idx")

mask = np.arange(len(loaded)) % 2 == 0
distances, ids = loaded.search_filtered(queries, 10, 64, mask)

loaded.remove(3)
loaded.remove_ids([5, 7])
print(loaded.active_size, loaded.deleted_count, loaded.is_deleted(3))
```

## Practical application: semantic document search
`python/semantic_search.py` searches 17,886 posts from 20 Newsgroups by meaning, using `bge-small-en-v1.5` embeddings (384 dimensions). All vector search is done by VectorForge, with no FAISS dependency. The first run downloads the dataset and model.

```powershell
$py="$PWD\.venv\Scripts\python.exe"
& $py python\semantic_search.py --query "satellite orbit and space shuttle mission" --compare-flat
& $py python\semantic_search.py --category sci.crypt --query "public key encryption algorithm" --compare-flat
& $py python\semantic_search.py --list-categories
& $py python\semantic_search.py --interactive
& $py python\semantic_search.py --serve
```

`--serve` starts a web UI at `http://127.0.0.1:8000`. It has no authentication, so keep it on localhost. Use `--rebuild` to rebuild the saved indexes.

For the first query above, HNSW took 0.325 ms against 1.454 ms for exact search (4.47x), with the same top 5. Saved indexes reload from disk in about 20 ms, against 5.62 s to build the HNSW index. Category filters cover about 5% of documents and are scanned exactly, so they show no speedup over Flat.

## Interactive search visualizer
`python/visualize_search.py` shows HNSW and IVF-Flat search on 2D clustered points, step by step, next to exact results. You can also insert and delete points live.

```powershell
& $py python\visualize_search.py --port 8001
```

Open `http://127.0.0.1:8001`. Options: `--points`, `--clusters`, `--seed` and `--host`. It has no authentication, so keep it on localhost.

## Benchmarks and analysis

**Hardware:** AMD Ryzen 7 7435HS (8 cores, 16 threads), 15.8 GB RAM, Windows, GCC 16.2.0, Release build. Timings are single runs on one laptop and vary between runs. The benchmark tables were measured with no deletions, before tombstone support was added.

### Scaling
Synthetic clustered data, 128 dimensions, L2, 1,000 queries, 1 thread. HNSW uses ef=100 and IVF-Flat nprobe=16. Memory is the measured process working-set increase.

| Vectors | Index | Recall@10 | Avg ms | QPS | Speedup vs Flat | Build s | Memory MB |
|---|---|---|---|---|---|---|---|
| 1k | Flat | 1.0000 | 0.0134 | 74398 | 1.00x | 0.00045 | 1.03 |
| 1k | HNSW | 1.0000 | 0.0426 | 23491 | 0.32x | 0.073 | 1.18 |
| 1k | IVF-Flat | 1.0000 | 0.0142 | 70238 | 0.94x | 0.0062 | 0.96 |
| 10k | Flat | 1.0000 | 0.2273 | 4400 | 1.00x | 0.0038 | 8.53 |
| 10k | HNSW | 1.0000 | 0.0853 | 11728 | 2.67x | 1.93 | 10.07 |
| 10k | IVF-Flat | 1.0000 | 0.0432 | 23142 | 5.26x | 0.102 | 7.27 |
| 50k | Flat | 1.0000 | 1.3762 | 727 | 1.00x | 0.017 | 32.19 |
| 50k | HNSW | 0.9999 | 0.1090 | 9174 | 12.63x | 13.04 | 38.57 |
| 50k | IVF-Flat | 1.0000 | 0.1182 | 8460 | 11.64x | 2.31 | 33.62 |
| 100k | Flat | 1.0000 | 2.6696 | 375 | 1.00x | 0.034 | 63.79 |
| 100k | HNSW | 0.9987 | 0.1667 | 5998 | 16.01x | 31.10 | 76.77 |
| 100k | IVF-Flat | 1.0000 | 0.2443 | 4094 | 10.93x | 8.24 | 68.34 |

![Latency, build time and memory by dataset size](benchmarks/scaling_tradeoff.png)

### SIFT1M vs FAISS 1.16.1
1M vectors, 128 dimensions, L2, 1,000 queries, 1 thread. HNSW: M=16, efConstruction=200. IVF-PQ: nlist=512, m=32, no re-ranking.

| Index | Setting | VectorForge recall@10 | VectorForge QPS | FAISS recall@10 | FAISS QPS |
|---|---|---|---|---|---|
| Flat | exact | 0.9991 | 34.6 | 0.9991 | 277.8 |
| HNSW | ef=16 | 0.8039 | 7168.0 | 0.7926 | 11611.6 |
| HNSW | ef=32 | 0.9042 | 4715.9 | 0.9005 | 6913.7 |
| HNSW | ef=64 | 0.9643 | 2908.9 | 0.9634 | 4120.0 |
| HNSW | ef=128 | 0.9886 | 1799.2 | 0.9904 | 2198.2 |
| HNSW | ef=256 | 0.9978 | 1062.2 | 0.9972 | 1127.5 |
| IVF-PQ | nprobe=1 | 0.3634 | 10363.3 | 0.3597 | 7496.6 |
| IVF-PQ | nprobe=4 | 0.6037 | 2960.8 | 0.6023 | 2437.1 |
| IVF-PQ | nprobe=16 | 0.6939 | 690.2 | 0.6939 | 727.1 |
| IVF-PQ | nprobe=64 | 0.7067 | 212.9 | 0.7084 | 196.5 |

| Build time | VectorForge | FAISS |
|---|---|---|
| Flat | 0.4 s | 0.2 s |
| HNSW | 718.9 s | 648.1 s |
| IVF-PQ | 70.9 s | 72.5 s |

![SIFT1M recall against throughput](benchmarks/sift_compare_1000000.png)

Exact recall of 0.9991 in both libraries is likely due to distance ties at the 10th neighbor. FAISS exact search is about 8x faster, most likely because it uses BLAS `sgemm` for query batches.

### Text embeddings
20 Newsgroups with `bge-small-en-v1.5`: 16,886 vectors, 1,000 queries, 384 dimensions, inner product on unit vectors (cosine similarity), 1 thread.

| Index | Setting | VectorForge recall@10 | VectorForge QPS | FAISS recall@10 | FAISS QPS |
|---|---|---|---|---|---|
| Flat | exact | 0.9999 | 902.9 | 1.0000 | 16478.7 |
| HNSW | ef=16 | 0.9478 | 18732.9 | 0.9281 | 20720.2 |
| HNSW | ef=64 | 0.9958 | 6406.0 | 0.9933 | 7828.4 |
| HNSW | ef=256 | 0.9998 | 2305.9 | 0.9994 | 2381.6 |
| IVF-PQ | nprobe=4 | 0.5758 | 17361.7 | 0.5832 | 15551.5 |
| IVF-PQ | nprobe=16 | 0.5956 | 7820.7 | 0.6166 | 8093.0 |
| IVF-PQ | nprobe=64 | 0.5960 | 2963.6 | 0.6186 | 2787.4 |

### Quantization
100k vectors, 128 dimensions. Memory is computed vector storage, without the 1 tombstone byte per vector added later.

| Index | Recall@10 | QPS | Vector MB |
|---|---|---|---|
| Flat | 1.000 | 394 | 48.8 |
| SQ8 | 0.976 | 640 | 12.2 |
| IVF-PQ m=16 | 0.303 | 5327 | 2.19 |
| IVF-PQ m=16, rerank 100 | 0.844 | 4672 | 2.19 + raw vectors |
| IVF-PQ m=32 | 0.585 | 2698 | 3.71 |
| IVF-PQ m=32, rerank 100 in RAM | 0.996 | 2558 | 3.71 + raw vectors |
| IVF-PQ m=32, rerank 100 via mmap | 0.996 | 1673 | 3.71 in RAM, raw vectors on disk |

![Memory, recall and throughput](benchmarks/memory_accuracy_speed.png)

### SIMD, threads and persistence

| Kernel | Scalar ns | AVX2 ns | Speedup |
|---|---|---|---|
| L2, 128D | 63.84 | 9.51 | 6.72x |
| Dot, 128D | 61.54 | 7.32 | 8.40x |
| L2, 768D | 552.70 | 74.26 | 7.44x |
| Dot, 768D | 543.45 | 62.25 | 8.73x |

Flat batch search over 100k vectors: 361 QPS on 1 thread, 558 on 2, 915 on 4 and 819 on 16.

HNSW over 100k vectors builds in 28.98 s, saves in 86.4 ms and loads in 99.8 ms (60.3 MB file). A raw vector file maps in 6.83 ms.

### Filtered search
QPS over 100k vectors. Recall@10 is 1.000 unless noted.

| Selectivity | Flat | HNSW graph only | HNSW with fallback | IVF-Flat |
|---|---|---|---|---|
| 50% | 257 | 3789 | 4073 | 5203 |
| 10% | 1015 | 1512 | 1566 | 11252 |
| 1% | 3783 | 74 (recall 0.9998) | 4925 | 40737 (recall 0.94) |

## Installation and build

Requirements: Windows, an AVX2 CPU for the fast kernels, GCC with C++20 (tested with w64devkit 2.12.1), CMake 3.20+, Ninja, and Python 3.13 for the bindings.

For a portable w64devkit under `D:\vectorforge\tools`:

```powershell
$env:PATH="D:\vectorforge\tools\w64devkit\bin;$env:PATH"
```

Build and test the C++ core:

```powershell
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

Build and test the Python extension:

```powershell
python -m venv .venv
$py="$PWD\.venv\Scripts\python.exe"
& $py -m pip install -r python\requirements.txt
cmake -S . -B build/py -G Ninja -DVECTORFORGE_PYTHON=ON "-DPython_EXECUTABLE=$py" "-Dpybind11_DIR=$(& $py -m pybind11 --cmakedir)"
cmake --build build/py --target vectorforge_py
& $py python\smoke_test.py
$env:PYTHONPATH="$PWD\python"
```

## Reproducing the benchmarks
These commands overwrite the result files in `benchmarks/`.

```powershell
Remove-Item benchmarks\results.csv -ErrorAction SilentlyContinue
foreach($n in 1000,10000,50000,100000){foreach($i in 'flat','hnsw','ivf'){.\build\benchmark.exe $i $n benchmarks\results.csv}}
.\build\quant_benchmark.exe | Set-Content -Encoding ascii benchmarks\quant_results.csv
.\build\simd_benchmark.exe
.\build\io_benchmark.exe
.\build\filter_benchmark.exe
& $py python\plot_benchmarks.py
& $py python\real_embeddings.py
curl.exe -L -C - --create-dirs -o data\sift-128-euclidean.hdf5 http://ann-benchmarks.com/sift-128-euclidean.hdf5
& $py -u python\compare_faiss.py
& $py python\plot_compare.py benchmarks\sift_compare_1000000.csv
```

## Limitations
- Windows only
- Single-threaded index construction
- Deletion uses tombstones: no compaction yet, and no in-place update
- One writer only: do not add or remove while another thread searches the same index
- No filtering for SQ8 or IVF-PQ
- Loading an index copies it into memory
- FAISS is faster at exact search and, on SIFT1M, at HNSW search

## License
MIT. See [LICENSE](LICENSE).