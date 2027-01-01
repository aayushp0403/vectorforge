# VectorForge Progress

## Environment
- Windows, PowerShell, VS Code
- w64devkit 2.12.1: GCC 16.2.0, CMake 4.5.1, Ninja 1.13.2
- C++20, AVX2/FMA

## Engine
- [x] Toolchain and project skeleton
- [x] Distance metrics, FlatIndex, Recall@K
- [x] HNSW
- [x] IVF-Flat
- [x] SQ8 and IVF-PQ
- [x] AVX2 kernels, aligned storage, batch search
- [x] Serialization and memory-mapped vectors
- [x] Bitset metadata filtering
- [x] Core hardening, HNSW visited table and greedy walk, IVF inner product fix

## Python
- [x] pybind11 bindings
- [x] Save/load and filtered search bindings
- [x] FAISS-free smoke test

## ACM IITR deliverables
- [x] Benchmarks at 1k, 10k, 50k and 100k, and on SIFT1M, with plots
- [x] Real-embedding comparison
- [x] Semantic document search application
- [x] DESIGN.md
- [x] README.md
- [x] LICENSE
- [x] Dynamic tombstone deletion
- [x] Interactive 2D search visualizer
- [ ] Demo video (record and add link to README.md)