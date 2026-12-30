import os
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(root / ".cache" / "huggingface"))

import faiss
import numpy as np
from fastembed import TextEmbedding
from sklearn.datasets import fetch_20newsgroups

import vectorforge as vf

K = 10
cache = root / "data" / "news_embeddings.npy"

if cache.exists():
    vectors = np.load(cache)
else:
    docs = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"),
                              data_home=str(root / ".cache" / "sklearn")).data
    texts = [d.strip()[:2000] for d in docs if len(d.strip()) > 50]
    model = TextEmbedding("BAAI/bge-small-en-v1.5", cache_dir=str(root / ".cache" / "fastembed"))
    vectors = np.asarray(list(model.embed(texts, batch_size=64)), dtype=np.float32)
    np.save(cache, vectors)

vectors = np.ascontiguousarray(vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
order = np.random.default_rng(42).permutation(len(vectors))
queries = np.ascontiguousarray(vectors[order[:1000]])
base = np.ascontiguousarray(vectors[order[1000:]])
dim = base.shape[1]
faiss.omp_set_num_threads(1)

exact = faiss.IndexFlatIP(dim)
exact.add(base)
truth = exact.search(queries, K)[1]
print(f"base={len(base)} queries={len(queries)} dim={dim}")


def evaluate(name, search):
    start = time.perf_counter()
    ids = search()
    qps = len(queries) / (time.perf_counter() - start)
    recall = np.mean([len(set(a) & set(b)) / K for a, b in zip(truth, ids)])
    print(f"{name:26} recall@10={recall:.4f} qps={qps:.1f}", flush=True)


flat = vf.FlatIndex(dim, "cosine")
flat.add(base)
evaluate("vectorforge flat", lambda: flat.search(queries, K)[1])
evaluate("faiss flat", lambda: exact.search(queries, K)[1])

hnsw = vf.HnswIndex(dim, "cosine")
hnsw.add(base)
ref_hnsw = faiss.IndexHNSWFlat(dim, 16, faiss.METRIC_INNER_PRODUCT)
ref_hnsw.hnsw.efConstruction = 200
ref_hnsw.add(base)
for ef in (16, 64, 256):
    ref_hnsw.hnsw.efSearch = ef
    evaluate(f"vectorforge hnsw ef={ef}", lambda: hnsw.search(queries, K, ef_search=ef)[1])
    evaluate(f"faiss hnsw ef={ef}", lambda: ref_hnsw.search(queries, K)[1])

pq = vf.IvfPqIndex(dim, 128, 48, "cosine")
pq.train(base)
pq.add(base)
quantizer = faiss.IndexFlatIP(dim)
ref_pq = faiss.IndexIVFPQ(quantizer, dim, 128, 48, 8, faiss.METRIC_INNER_PRODUCT)
ref_pq.train(base)
ref_pq.add(base)
for nprobe in (4, 16, 64):
    ref_pq.nprobe = nprobe
    evaluate(f"vectorforge ivfpq np={nprobe}", lambda: pq.search(queries, K, nprobe=nprobe)[1])
    evaluate(f"faiss ivfpq np={nprobe}", lambda: ref_pq.search(queries, K)[1])