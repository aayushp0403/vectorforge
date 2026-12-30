import argparse
import csv
import time
from pathlib import Path

import faiss
import h5py
import numpy as np

import vectorforge as vf

K = 10
M = 16
EF_CONSTRUCTION = 200
NLIST = 512
PQ_M = 32

parser = argparse.ArgumentParser()
parser.add_argument("--count", type=int, default=1_000_000)
parser.add_argument("--queries", type=int, default=1000)
args = parser.parse_args()

root = Path(__file__).resolve().parents[1]
with h5py.File(root / "data" / "sift-128-euclidean.hdf5", "r") as f:
    total = f["train"].shape[0]
    count = min(args.count, total)
    base = np.ascontiguousarray(f["train"][:count], dtype=np.float32)
    queries = np.ascontiguousarray(f["test"][: args.queries], dtype=np.float32)
    truth = f["neighbors"][: len(queries), :K] if count == total else None

dim = base.shape[1]
faiss.omp_set_num_threads(1)

if truth is None:
    exact = faiss.IndexFlatL2(dim)
    exact.add(base)
    truth = exact.search(queries, K)[1]
    del exact

rng = np.random.default_rng(42)
sample = base[rng.choice(count, min(count, 20000), replace=False)]
rows = []


def build(action):
    start = time.perf_counter()
    action()
    return time.perf_counter() - start


def evaluate(library, index, param, build_s, search):
    start = time.perf_counter()
    ids = search()
    elapsed = time.perf_counter() - start
    recall = np.mean([len(set(a) & set(b)) / K for a, b in zip(truth, ids)])
    qps = len(queries) / elapsed
    rows.append([library, index, param, count, recall, qps, build_s])
    print(f"{library:11} {index:6} param={param:<4} recall@10={recall:.4f} "
          f"qps={qps:.1f} build_s={build_s:.1f}", flush=True)


def run_flat():
    ours = vf.FlatIndex(dim)
    seconds = build(lambda: ours.add(base))
    evaluate("vectorforge", "flat", 0, seconds, lambda: ours.search(queries, K)[1])
    del ours

    ref = faiss.IndexFlatL2(dim)
    seconds = build(lambda: ref.add(base))
    evaluate("faiss", "flat", 0, seconds, lambda: ref.search(queries, K)[1])


def run_hnsw():
    values = (16, 32, 64, 128, 256)

    ours = vf.HnswIndex(dim, m=M, ef_construction=EF_CONSTRUCTION)
    seconds = build(lambda: ours.add(base))
    for ef in values:
        evaluate("vectorforge", "hnsw", ef, seconds,
                 lambda: ours.search(queries, K, ef_search=ef)[1])
    del ours

    ref = faiss.IndexHNSWFlat(dim, M)
    ref.hnsw.efConstruction = EF_CONSTRUCTION
    seconds = build(lambda: ref.add(base))
    for ef in values:
        ref.hnsw.efSearch = ef
        evaluate("faiss", "hnsw", ef, seconds, lambda: ref.search(queries, K)[1])


def run_ivfpq():
    values = (1, 4, 16, 64)

    ours = vf.IvfPqIndex(dim, nlist=NLIST, m=PQ_M)

    def build_ours():
        ours.train(sample)
        ours.add(base)

    seconds = build(build_ours)
    for nprobe in values:
        evaluate("vectorforge", "ivfpq", nprobe, seconds,
                 lambda: ours.search(queries, K, nprobe=nprobe)[1])
    del ours

    quantizer = faiss.IndexFlatL2(dim)
    ref = faiss.IndexIVFPQ(quantizer, dim, NLIST, PQ_M, 8)

    def build_ref():
        ref.train(sample)
        ref.add(base)

    seconds = build(build_ref)
    for nprobe in values:
        ref.nprobe = nprobe
        evaluate("faiss", "ivfpq", nprobe, seconds, lambda: ref.search(queries, K)[1])


run_flat()
run_hnsw()
run_ivfpq()

output = root / "benchmarks" / f"sift_compare_{count}.csv"
with open(output, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["library", "index", "param", "count", "recall_at_10", "qps", "build_s"])
    writer.writerows(rows)
print(f"saved {output}")