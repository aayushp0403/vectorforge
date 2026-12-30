import numpy as np
import faiss
import vectorforge as vf

rng = np.random.default_rng(1)
data = rng.random((5000, 32), dtype=np.float32)
queries = rng.random((100, 32), dtype=np.float32)

reference = faiss.IndexFlatL2(32)
reference.add(data)
_, truth = reference.search(queries, 10)


def recall(ids):
    return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(truth, ids)])


flat = vf.FlatIndex(32)
flat.add(data)
sq8 = vf.Sq8Index(32)
sq8.train(data)
sq8.add(data)
hnsw = vf.HnswIndex(32)
hnsw.add(data)
ivf = vf.IvfFlatIndex(32, nlist=64)
ivf.train(data)
ivf.add(data)
pq = vf.IvfPqIndex(32, nlist=64, m=8)
pq.train(data)
pq.add(data)

results = {
    "flat": recall(flat.search(queries, 10)[1]),
    "sq8": recall(sq8.search(queries, 10)[1]),
    "hnsw": recall(hnsw.search(queries, 10, ef_search=100)[1]),
    "ivf": recall(ivf.search(queries, 10, nprobe=64)[1]),
    "ivfpq": recall(pq.search(queries, 10, nprobe=64)[1]),
}
for name, value in results.items():
    print(f"{name}: recall@10={value:.3f}")

assert results["flat"] > 0.999
assert results["hnsw"] > 0.95
assert results["ivf"] > 0.999
print("Python bindings OK")