# VectorForge

A vector search engine written from scratch in C++20, with Python bindings. The C++ core uses no vector-search libraries. FAISS is used only as a baseline.

## Features
- Exact (flat), HNSW, IVF-Flat, SQ8 and IVF-PQ indexes
- L2, inner product and cosine metrics
- AVX2/FMA kernels with scalar fallback, multithreaded batch search
- Binary save/load and memory-mapped raw vectors for re-ranking
- Bitset metadata filtering
- pybind11 bindings

## SIFT1M: VectorForge vs FAISS 1.16.1
1M vectors, 128 dimensions, 1,000 queries, 1 thread. HNSW: M=16, efConstruction=200. IVF-PQ: nlist=512, m=32, no re-ranking.

| Index | Setting | VectorForge recall@10 | VectorForge QPS | FAISS recall@10 | FAISS QPS |
|---|---|---|---|---|---|
| Flat | exact | 0.9991 | 41 | 0.9991 | 409 |
| HNSW | ef=16 | 0.804 | 5231 | 0.793 | 9949 |
| HNSW | ef=64 | 0.964 | 2733 | 0.963 | 3669 |
| HNSW | ef=256 | 0.998 | 923 | 0.997 | 1001 |
| IVF-PQ | nprobe=4 | 0.604 | 2461 | 0.602 | 2036 |
| IVF-PQ | nprobe=16 | 0.694 | 664 | 0.694 | 570 |
| IVF-PQ | nprobe=64 | 0.707 | 179 | 0.708 | 163 |

Build time: HNSW 734 s (FAISS 740 s), IVF-PQ 94 s (FAISS 86 s).

![Recall vs QPS](benchmarks/sift_compare_1000000.png)

## Text embeddings
20 Newsgroups encoded with bge-small-en-v1.5: 16,886 vectors, 384 dimensions, cosine similarity, 1 thread.

| Index | VectorForge recall@10 | VectorForge QPS | FAISS recall@10 | FAISS QPS |
|---|---|---|---|---|
| Flat | 0.9999 | 500 | 1.000 | 18346 |
| HNSW ef=16 | 0.948 | 8915 | 0.928 | 14869 |
| HNSW ef=64 | 0.996 | 3122 | 0.993 | 5270 |
| IVF-PQ nprobe=16 | 0.602 | 7042 | 0.617 | 5314 |

## Engine benchmarks
The results in this section use synthetic clustered data: 100k vectors, 128 dimensions.

**SIMD:** AVX2 distance kernels are 7.5x to 9.7x faster than scalar (128 and 768 dimensions).

**Quantization**

| Index | Recall@10 | Vector storage (MB) |
|---|---|---|
| Flat | 1.000 | 48.8 |
| SQ8 | 0.976 | 12.2 |
| IVF-PQ m=32 | 0.585 | 3.7 |
| IVF-PQ m=32, top 100 re-ranked from mapped file | 0.996 | 3.7 in RAM, raw vectors on disk |

**Persistence:** loading a saved HNSW index takes 94 ms, against 29 s to build it.

**Filtered search (QPS)**

| Selectivity | Flat | HNSW graph only | HNSW with fallback | IVF |
|---|---|---|---|---|
| 50% | 398 | 4938 | 5572 | 6820 |
| 10% | 1270 | 2106 | 2090 | 17062 |
| 1% | 5208 | 101 | 9373 | 73982 (recall 0.94) |

Recall@10 is at least 0.999 except where noted. Below 5% selectivity, HNSW switches to brute force over the allowed IDs.

## Limitations
- Windows only (Win32 memory mapping and process memory APIs)
- Index construction is single-threaded
- FAISS is much faster at exact search, and faster at HNSW search in most settings
- Each timing is a single run on one laptop

## Build
Requires GCC with C++20, CMake 3.20+ and Ninja. Tested with w64devkit (GCC 16.2).

```powershell
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

## Python
```powershell
python -m venv .venv
$py="$PWD\.venv\Scripts\python.exe"
& $py -m pip install -r python\requirements.txt
cmake -S . -B build/py -G Ninja -DVECTORFORGE_PYTHON=ON "-DPython_EXECUTABLE=$py" "-Dpybind11_DIR=$(& $py -m pybind11 --cmakedir)"
cmake --build build/py --target vectorforge_py
& $py python\smoke_test.py
curl.exe -L --create-dirs -o data\sift-128-euclidean.hdf5 http://ann-benchmarks.com/sift-128-euclidean.hdf5
& $py python\compare_faiss.py
```