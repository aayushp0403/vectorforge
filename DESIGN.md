# VectorForge Design

## 1. Architecture

VectorForge is a header-only C++20 vector search library. A pybind11 module exposes it to Python, and the search application is built on that module. The core uses no vector-search libraries. FAISS appears only in benchmark scripts.

```text
include/vectorforge/   C++ core (header-only)
python/                bindings, smoke test, search app, visualizer, comparison and plot scripts
tests/                 CTest programs
benchmarks/            C++ benchmarks, result CSVs, plots
CMakeLists.txt         build definition
```

```text
semantic_search.py / scripts
        |
   pybind11 module (bindings.cpp)
        |
   Flat | HNSW | IVF-Flat | SQ8 | IVF-PQ
        |
   distance kernels, k-means, bitset, serialization, mmap
```

## 2. Metrics and storage

All metrics return a value where smaller means closer.

| Metric | Value |
|---|---|
| L2 | squared Euclidean distance |
| Inner product | `-dot(a, b)` |
| Cosine | `1 - cos(a, b)` |

For cosine, Flat, HNSW, IVF-Flat, SQ8 and IVF-PQ normalize vectors on insert and queries on search, so scoring needs one dot product. A zero vector stays zero and has distance 1.

IDs are sequential `uint32_t` values in insertion order. Flat, HNSW and IVF-Flat store vectors in a 64-byte aligned buffer (`AlignedAllocator`).

The L2 and dot kernels have AVX2/FMA and scalar versions. The CPU is checked at runtime. The AVX2 version processes 16 floats per step, then 8, then a scalar tail. MinGW builds add `-Wa,-muse-unaligned-vector-move` to avoid faults from misaligned AVX stack spills on Windows.

`batch_search` splits queries over `std::jthread` workers using an atomic counter. With one thread it runs on the caller.

## 3. Indexes

### FlatIndex
Scores every vector and keeps the best k in a bounded heap. It is exact and serves as ground truth.

### HnswIndex
A layered proximity graph. Each node gets a top level `floor(-ln(u) / ln(M))`, so higher layers are exponentially sparser. Defaults are `M = 16` and `efConstruction = 200`. Layer 0 allows `2M` links per node and upper layers allow `M`.

- **Upper layers:** a greedy walk moves to the closest neighbor until none is closer. It allocates nothing.
- **Insertion:** a beam search of width `efConstruction` finds candidates on each layer the node joins.
- **Neighbor selection:** a candidate is kept if it is closer to the node than to any neighbor already chosen. This keeps links in different directions. Remaining slots are filled from the rejected candidates.
- **Search:** layer 0 uses a beam of width `max(efSearch, k)`.
- **Visited set:** `visited.hpp` keeps a `thread_local` array of generation tags. Starting a search increments the tag instead of clearing the array, which is cleared only when the counter wraps.

### IvfFlatIndex and k-means
`kmeans.hpp` seeds centroids with k-means++ (weighted by squared L2) and runs Lloyd iterations. Assignment and query probing use the index metric. Centroids are normalized for cosine. An empty cluster is reseeded from a random point. A query scores all `nlist` centroids and scans the `nprobe` closest lists.

### Sq8Index
Training records the minimum and range of each dimension. A vector is stored as one byte per dimension, and values outside the trained range are clamped. The AVX2 kernel decodes 8 codes at a time and accumulates the distance with fused multiply-add, without writing a decoded vector.

### IvfPqIndex
A coarse k-means quantizer assigns each vector to a list. The residual from the centroid is split into `m` sub-vectors, each encoded as one of 256 codewords. Training uses up to 20,000 samples (more if `nlist` requires it).

Queries are not quantized (asymmetric distance). For L2 a lookup table is built from the query residual for each probed list. For inner product and cosine one table is built per query and a per-list centroid term is added.

PQ distances are approximate. `rerank()` recomputes exact distances for the top candidates from raw vectors, which can live in a memory-mapped file.

### Tombstone deletion
All five indexes share `Tombstones` (`tombstones.hpp`): one byte per slot and a deleted count. `remove(id)` is O(1). It returns false if the ID is already deleted and throws if it is out of range. `size()` still counts every slot, so IDs and filter lengths do not change. `active_size()` excludes deleted slots. New vectors get new IDs.

Flat, SQ8 and both IVF indexes skip deleted IDs while scanning. HNSW still walks through deleted nodes so the graph stays connected, but never returns them. When 5% or less of the slots are active, unfiltered HNSW search scans the active vectors instead. Filtered search applies the same kind of threshold to the number of IDs that are both allowed and active.

`memory_bytes()` for SQ8 and IVF-PQ includes the tombstone byte. There is no compaction, so deleted vectors and links stay in memory. `remove()` is not safe while another thread searches the same index.

## 4. Persistence and I/O

Index files start with the magic `VFI3` and an index type ID, followed by parameters and length-prefixed arrays. Loading checks:

- lengths against the remaining file size
- metric, dimensions and array sizes
- entry point, node levels and neighbor IDs (HNSW)
- list sizes and vector IDs (IVF)
- that no trailing bytes remain
- one tombstone byte per vector, each 0 or 1 (the deleted count is recomputed)

`VFI3` added tombstones. Older `VFI2` files are rejected.

Loading reads through a mapped file and **copies** the data into memory. It fills a temporary index first, so a failed load leaves the target unchanged.

Raw vector files have a 64-byte header (`VectorFileHeader`) followed by floats. `MappedVectors` exposes them without copying, using `CreateFileMapping` and `MapViewOfFile`.

The format depends on the platform's byte order and type sizes. The HNSW random generator state is not saved.

## 5. Metadata filtering

A `Bitset` marks allowed IDs. It is applied during search, not to the results afterwards.

- **Flat** and **IVF-Flat** score only allowed vectors. IVF-Flat can miss matches in lists it does not probe.
- **HNSW** traverses through all nodes but collects only allowed ones. When few IDs are allowed, the walk has to visit much of the graph, so below `brute_force_below` (default 0.05) it scans the allowed IDs instead.

`semantic_search.py` uses 0.10 because each of its 20 categories is under 6% of the corpus, close to the default threshold. A query unrelated to the chosen category took 3.52 ms with graph search. With the higher threshold, category filters are scanned exactly, and an off-topic query took 0.27-0.34 ms (a different query text).

## 6. Complexity

`n` vectors, `d` dimensions, `I` k-means iterations, `s` training samples, `m` PQ sub-vectors. HNSW costs are typical behavior, not worst-case bounds.

| Index | Build | Query | Memory |
|---|---|---|---|
| Flat | O(nd) | O(nd + n log k) | 4nd bytes |
| HNSW | about O(n log n · efC · d) | about O((log n + ef) · M · d) | 4nd bytes + O(nM) links |
| IVF-Flat | O(I·s·nlist·d + n·nlist·d) | O(nlist·d + nprobe·(n/nlist)·d) | 4nd + 4n + 4·nlist·d bytes |
| SQ8 | O(nd) | O(nd) | n(d + 1) + 8d bytes |
| IVF-PQ | O(I·s·(nlist + 256)·d + n·(nlist + 256)·d) | O(nlist·d + nprobe·256·d + nprobe·(n/nlist)·m) for L2 | n(m + 5) + 4d(nlist + 256) bytes |

Every index also keeps 1 tombstone byte per vector. The IVF query costs assume balanced lists. For inner product and cosine, the IVF-PQ table term is 256·d once. The k-means++ seeding adds O(s·k·d) for k centroids.

## 7. Findings and trade-offs

All timings are single runs on one laptop (Ryzen 7 7435HS). Explanations marked "likely" were not isolated by experiment. The SIFT1M and synthetic results were measured with no deletions, before tombstone support was added.

**Small datasets favor Flat.** At 1,000 vectors Flat runs at 74,398 QPS and HNSW (ef=100) at 23,491 QPS. HNSW examines a large share of such a small set and also pays for heaps, a visited set and irregular memory access. Its cost grows much more slowly, and at 100k it is 16.0x faster than Flat.

**Batch search stops scaling early.** Flat over 100k vectors reaches 915 QPS on 4 threads and 819 QPS on 16. Memory bandwidth is the likely limit, since every query reads the whole array. Shared cores and clock changes may also contribute.

**FAISS exact search is about 8x faster on SIFT1M** (277.8 vs 34.6 QPS). The likely main reason is that FAISS switches to BLAS matrix multiplication (`sgemm`) for large query batches. VectorForge computes one query-vector pair at a time and reads the 1M vectors once per query.

**FAISS HNSW is 1.06x-1.62x faster** at similar recall. FAISS keeps neighbor lists in contiguous storage and prefetches during traversal. VectorForge uses nested vectors, which adds pointer chasing. This is the likely main cause. The gap narrows as `ef` grows.

**IVF-PQ is mixed.** On SIFT1M, VectorForge is at 0.95x-1.38x of FAISS throughput with nearly equal recall. On unit-vector embeddings with inner product, recall@10 at nprobe=64 is 0.596 against 0.619. FAISS uses spherical k-means (normalized centroids) for inner product, while VectorForge leaves them unnormalized. This may explain part of the gap but not all: VectorForge's earlier cosine mode, with normalized centroids, reached 0.606.

**Exact recall on SIFT1M is 0.9991, not 1.** Both libraries report the same value. The likely cause is equal L2 distances at the 10th-neighbor boundary, where the dataset's ground truth picked a different ID.

## 8. Limitations

- Windows only, because of memory mapping and process memory APIs.
- Index construction is single-threaded.
- Deletion uses tombstones: no compaction, no memory reclamation and no in-place update.
- No filtering for SQ8 or IVF-PQ.
- Loading an index copies it into memory.
- Adding or removing while another thread searches the same index is not safe.

## 9. Possible improvements

- POSIX `mmap` for Linux and macOS.
- Parallel HNSW construction with per-node locks.
- A flat, contiguous level-0 adjacency array with prefetching.
- Compaction to reclaim deleted slots.
- Filtering for SQ8 and IVF-PQ.
- Spherical k-means for inner product on unit vectors.
- Batched matrix-based distances for exact search.

## 10. Search tracing and visualizer
`HnswIndex::search_trace()` returns the entry point, upper-layer greedy hops, layer-0 visits or fallback scans, the distance evaluation count and the results. `IvfFlatIndex::search_trace()` returns the probed cells, scanned IDs, evaluation count and results. Tests check that traced results match `search()`, including after deletions. The trace code is separate from the normal search path. Read-only helpers expose HNSW levels and neighbors, IVF centroids and list contents.

`python/visualize_search.py` is a local web app on 2D points. It animates these traces, compares them with exact search, and inserts or deletes points in the live indexes.