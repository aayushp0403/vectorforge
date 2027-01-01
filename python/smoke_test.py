import tempfile
from pathlib import Path

import numpy as np

import vectorforge as vf

DIM = 32
K = 10

root = Path(__file__).resolve().parents[1]
cache = root / ".cache"
cache.mkdir(exist_ok=True)

rng = np.random.default_rng(1)
data = rng.random((5000, DIM), dtype=np.float32) - 0.5
queries = rng.random((100, DIM), dtype=np.float32) - 0.5


def recall(truth, ids):
    return np.mean([len(set(a) & set(b)) / K for a, b in zip(truth, ids)])


def raises(error, action):
    try:
        action()
    except error:
        return True
    return False


def make(metric):
    indexes = {
        "flat": vf.FlatIndex(DIM, metric),
        "sq8": vf.Sq8Index(DIM, metric),
        "hnsw": vf.HnswIndex(DIM, metric),
        "ivf": vf.IvfFlatIndex(DIM, nlist=64, metric=metric),
        "ivfpq": vf.IvfPqIndex(DIM, nlist=64, m=8, metric=metric),
    }
    for index in indexes.values():
        if hasattr(index, "train"):
            index.train(data)
        index.add(data)
    return indexes


def run(name, index, threads=1):
    if name == "hnsw":
        return index.search(queries, K, ef_search=200, threads=threads)
    if name in ("ivf", "ivfpq"):
        return index.search(queries, K, nprobe=64, threads=threads)
    return index.search(queries, K, threads=threads)

def check_traces():
    hnsw = vf.HnswIndex(DIM)
    hnsw.add(data)
    ivf = vf.IvfFlatIndex(DIM, nlist=32)
    ivf.train(data)
    ivf.add(data)

    def parity(fallback):
        for query in queries[:20]:
            for trace, found in (
                (hnsw.search_trace(query, K, 100),
                 hnsw.search(query[None], K, ef_search=100)),
                (ivf.search_trace(query, K, 8), ivf.search(query[None], K, nprobe=8)),
            ):
                count = len(trace["ids"])
                assert np.array_equal(trace["ids"], found[1][0][:count])
                assert np.array_equal(trace["distances"], found[0][0][:count])
                assert (found[1][0][count:] == -1).all()
                assert trace["distance_evals"] > 0
            walk = hnsw.search_trace(query, K, 100)
            assert walk["steps"] and walk["used_fallback"] == fallback

    parity(False)
    assert ivf.centroids().shape == (32, DIM)
    assert sum(len(ids) for ids in ivf.list_ids()) == len(ivf)
    snapshot = hnsw.graph_snapshot()
    assert len(snapshot["levels"]) == len(hnsw)
    assert len(snapshot["edges_by_layer"]) == snapshot["max_level"] + 1

    for index in (hnsw, ivf):
        index.remove_ids(np.arange(0, len(data), 2))
    parity(False)
    for index in (hnsw, ivf):
        index.remove_ids(np.flatnonzero(np.arange(len(data)) % 33))
    parity(True)
    for index in (hnsw, ivf):
        index.remove_ids(np.arange(len(data)))
    assert len(hnsw.search_trace(queries[0], K, 100)["ids"]) == 0
    assert len(ivf.search_trace(queries[0], K, 8)["ids"]) == 0
    assert raises(ValueError, lambda: hnsw.search_trace(queries[:2], K, 100))
    print("trace parity OK")
def check_exact():
    flat = vf.FlatIndex(DIM)
    flat.add(data)
    ids = flat.search(queries, K)[1]
    squared = ((queries[:, None, :] - data[None, :, :]) ** 2).sum(axis=2)
    assert recall(np.argsort(squared, axis=1)[:, :K], ids) > 0.999


def check_metric(metric):
    indexes = make(metric)
    truth = indexes["flat"].search(queries, K)[1]
    limits = {
        "flat": 0.999,
        "sq8": 0.95,
        "hnsw": 0.95 if metric == "l2" else 0.90,
        "ivf": 0.999,
        "ivfpq": 0.30,
    }
    for name, index in indexes.items():
        distances, ids = run(name, index)
        threaded_distances, threaded_ids = run(name, index, threads=4)
        assert np.array_equal(ids, threaded_ids)
        assert np.array_equal(distances, threaded_distances)
        value = recall(truth, ids)
        print(f"{metric:6} {name:5} recall@10={value:.3f}")
        assert value >= limits[name]
    return indexes


def empty_like(name):
    if name == "flat":
        return vf.FlatIndex(2)
    if name == "sq8":
        return vf.Sq8Index(2)
    if name == "hnsw":
        return vf.HnswIndex(2)
    if name == "ivf":
        return vf.IvfFlatIndex(2, nlist=1)
    return vf.IvfPqIndex(2, nlist=1, m=1)


def check_persistence(indexes, folder):
    for name, index in indexes.items():
        path = folder / f"{name}.idx"
        index.save(path)
        loaded = empty_like(name)
        loaded.load(str(path))
        assert loaded.dim == DIM and len(loaded) == len(data)
        distances, ids = run(name, index)
        loaded_distances, loaded_ids = run(name, loaded)
        assert np.array_equal(ids, loaded_ids)
        assert np.array_equal(distances, loaded_distances)

        wrong = empty_like("flat" if name != "flat" else "hnsw")
        assert raises(RuntimeError, lambda: wrong.load(path))

        content = path.read_bytes()
        for corrupt in (content[: len(content) // 2], content + b"x", b"junk"):
            path.write_bytes(corrupt)
            assert raises(RuntimeError, lambda: loaded.load(path))
        assert np.array_equal(run(name, loaded)[1], ids)

        loaded.add(data[:1])
        assert len(loaded) == len(data) + 1
    print("save/load OK")


def check_filtering(indexes):
    flat, hnsw, ivf = indexes["flat"], indexes["hnsw"], indexes["ivf"]
    for step in (2, 10):
        mask = np.arange(len(data)) % step == 0
        truth = flat.search_filtered(queries, K, mask)[1]
        allowed = np.flatnonzero(mask)
        squared = ((queries[:, None, :] - data[None, allowed, :]) ** 2).sum(axis=2)
        assert recall(allowed[np.argsort(squared, axis=1)[:, :K]], truth) > 0.999

        graph = hnsw.search_filtered(queries, K, 200, mask, brute_force_below=0.0, threads=4)[1]
        brute = hnsw.search_filtered(queries, K, 200, mask, brute_force_below=1.0)[1]
        probed = ivf.search_filtered(queries, K, 64, mask)[1]
        for ids in (truth, graph, brute, probed):
            assert (ids >= 0).all() and mask[ids].all()
        assert np.array_equal(brute, truth)
        assert np.array_equal(probed, truth)
        value = recall(truth, graph)
        print(f"filter 1/{step} hnsw graph recall@10={value:.3f}")
        assert value >= 0.90

    nothing = np.zeros(len(data), dtype=bool)
    assert (flat.search_filtered(queries, K, nothing)[1] == -1).all()
    assert (hnsw.search_filtered(queries, K, 50, nothing, brute_force_below=0.0)[1] == -1).all()
    assert (ivf.search_filtered(queries, K, 4, nothing)[1] == -1).all()

    for bad in (nothing[:-1], nothing.reshape(-1, 1), nothing.astype(np.int32)):
        assert raises(ValueError, lambda: flat.search_filtered(queries, K, bad))
        assert raises(ValueError, lambda: hnsw.search_filtered(queries, K, 50, bad))
        assert raises(ValueError, lambda: ivf.search_filtered(queries, K, 4, bad))
    print("filtering OK")

def check_deletion(folder):
    indexes = make("l2")
    for name, index in indexes.items():
        ids = run(name, index)[1]
        first = int(ids[0, 0])
        assert index.remove(first) and not index.remove(first)
        victims = np.unique(ids[:10])
        assert index.remove_ids(victims) == len(victims) - 1
        assert all(index.is_deleted(int(i)) for i in victims)
        assert len(index) == len(data)
        assert index.deleted_count == len(victims)
        assert index.active_size == len(data) - len(victims)

    truth = run("flat", indexes["flat"])[1]
    removed = [i for i in range(len(data)) if indexes["flat"].is_deleted(i)]
    for name, index in indexes.items():
        index.remove_ids(removed)
        ids = run(name, index)[1]
        assert (ids >= 0).all() and not np.isin(ids, removed).any()
        value = recall(truth, ids)
        print(f"deleted {name:5} recall@10={value:.3f}")
        assert value >= (0.30 if name == "ivfpq" else 0.95)

        path = folder / f"{name}_deleted.idx"
        index.save(path)
        loaded = empty_like(name)
        loaded.load(path)
        assert loaded.deleted_count == index.deleted_count
        assert np.array_equal(run(name, loaded)[1], ids)

        new_id = len(index)
        index.add(queries[:1])
        assert not index.is_deleted(new_id)
        if name != "ivfpq":
            assert run(name, index)[1][0, 0] == new_id

    mask = np.arange(len(indexes["flat"])) % 2 == 0
    flat, hnsw, ivf = indexes["flat"], indexes["hnsw"], indexes["ivf"]
    for found in (
        flat.search_filtered(queries, K, mask)[1],
        hnsw.search_filtered(queries, K, 200, mask, brute_force_below=0.0)[1],
        hnsw.search_filtered(queries, K, 200, mask)[1],
        ivf.search_filtered(queries, K, 64, mask)[1],
    ):
        assert (found >= 0).all() and mask[found].all()
        assert not np.isin(found, removed).any()

    for name, index in indexes.items():
        before = index.deleted_count
        assert raises(IndexError, lambda: index.remove(-1))
        assert raises(IndexError, lambda: index.remove(len(index)))
        assert raises(IndexError, lambda: index.is_deleted(len(index)))
        live = next(i for i in range(len(index)) if not index.is_deleted(i))
        assert raises(IndexError, lambda: index.remove_ids([live, len(index)]))
        assert raises(ValueError, lambda: index.remove_ids([1.5]))
        assert raises(ValueError, lambda: index.remove_ids(np.zeros((2, 2), dtype=int)))
        assert index.deleted_count == before and index.remove_ids([]) == 0
        index.remove_ids(np.arange(len(index)))
        assert index.active_size == 0
        assert (run(name, index)[1] == -1).all()
    print("deletion OK")
check_exact()
l2 = check_metric("l2")
check_metric("cosine")
check_metric("ip")
with tempfile.TemporaryDirectory(dir=cache) as temporary:
    check_persistence(l2, Path(temporary))
    check_deletion(Path(temporary))
check_filtering(make("l2"))
check_traces()
print("Python bindings OK")