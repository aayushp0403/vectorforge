import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

root = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = str(root / ".cache" / "huggingface")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np

import vectorforge as vf

MODEL = "BAAI/bge-small-en-v1.5"
DATA = root / "data"
EMBEDDINGS = DATA / "news_embeddings.npy"
META = DATA / "news_meta.json"
HNSW = DATA / "news_hnsw.idx"
FLAT = DATA / "news_flat.idx"
SNIPPET = 300
MAX_K = 50
MAX_EF = 2000

embedder = None


def model():
    global embedder
    if embedder is None:
        from fastembed import TextEmbedding

        embedder = TextEmbedding(MODEL, cache_dir=str(root / ".cache" / "fastembed"))
    return embedder


def normalize(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.ascontiguousarray(vectors / np.where(norms == 0, 1, norms), dtype=np.float32)


def build():
    from sklearn.datasets import fetch_20newsgroups

    start = time.perf_counter()
    DATA.mkdir(exist_ok=True)
    META.unlink(missing_ok=True)

    news = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"),
                              data_home=str(root / ".cache" / "sklearn"))
    kept = [(d, int(t)) for d, t in zip(news.data, news.target) if len(d.strip()) > 50]
    print(f"documents: {len(kept)}")

    vectors = np.load(EMBEDDINGS) if EMBEDDINGS.exists() else None
    if vectors is None or len(vectors) != len(kept):
        print("embedding documents, this takes a while")
        texts = [d.strip()[:2000] for d, _ in kept]
        vectors = np.asarray(list(model().embed(texts, batch_size=64)), dtype=np.float32)
        np.save(EMBEDDINGS, vectors)
    else:
        print("reusing cached embeddings")
    vectors = normalize(vectors)

    index_start = time.perf_counter()
    hnsw = vf.HnswIndex(vectors.shape[1], "ip")
    hnsw.add(vectors)
    hnsw_seconds = time.perf_counter() - index_start

    flat = vf.FlatIndex(vectors.shape[1], "ip")
    flat.add(vectors)

    hnsw.save(HNSW)
    flat.save(FLAT)
    meta = {
        "categories": list(news.target_names),
        "labels": [t for _, t in kept],
        "snippets": [" ".join(d.split())[:SNIPPET] for d, _ in kept],
    }
    META.write_text(json.dumps(meta), encoding="utf-8")
    print(f"HNSW build: {hnsw_seconds:.2f} s, total build: {time.perf_counter() - start:.2f} s")


class Engine:
    def __init__(self):
        start = time.perf_counter()
        meta = json.loads(META.read_text(encoding="utf-8"))
        self.meta_ms = (time.perf_counter() - start) * 1000
        self.categories = meta["categories"]
        self.labels = np.array(meta["labels"])
        self.snippets = meta["snippets"]

        self.hnsw = vf.HnswIndex(2, "ip")
        start = time.perf_counter()
        self.hnsw.load(HNSW)
        self.hnsw_ms = (time.perf_counter() - start) * 1000

        self.flat = vf.FlatIndex(2, "ip")
        start = time.perf_counter()
        self.flat.load(FLAT)
        self.flat_ms = (time.perf_counter() - start) * 1000

        count = len(self.labels)
        if not len(self.hnsw) == len(self.flat) == len(self.snippets) == count:
            raise ValueError("saved files do not match")
        self.counts = np.bincount(self.labels, minlength=len(self.categories))

    def info(self):
        return {
            "documents": len(self.labels),
            "dim": self.hnsw.dim,
            "hnsw_load_ms": self.hnsw_ms,
            "flat_load_ms": self.flat_ms,
            "meta_load_ms": self.meta_ms,
            "categories": [{"name": n, "count": int(c)}
                           for n, c in zip(self.categories, self.counts)],
        }

    def search(self, query, k=5, ef=64, category=None, compare=False):
        query = query.strip()
        if not query or len(query) > 2000:
            raise ValueError("query must have 1 to 2000 characters")
        if not 1 <= k <= MAX_K:
            raise ValueError(f"k must be between 1 and {MAX_K}")
        if not 1 <= ef <= MAX_EF:
            raise ValueError(f"ef must be between 1 and {MAX_EF}")
        if category and category not in self.categories:
            raise ValueError(f"unknown category: {category}")

        start = time.perf_counter()
        vector = normalize(np.asarray(list(model().embed([query])), dtype=np.float32))
        embed_ms = (time.perf_counter() - start) * 1000

        mask = self.labels == self.categories.index(category) if category else None

        start = time.perf_counter()
        if mask is None:
            distances, ids = self.hnsw.search(vector, k, ef_search=ef)
        else:
            distances, ids = self.hnsw.search_filtered(vector, k, ef, mask,
                                                       brute_force_below=0.10)
        hnsw_ms = (time.perf_counter() - start) * 1000

        response = {
            "embed_ms": embed_ms,
            "hnsw_ms": hnsw_ms,
            "selectivity": 100.0 if mask is None else float(mask.mean() * 100),
            "results": [
                {
                    "rank": rank,
                    "id": int(i),
                    "similarity": float(-d),
                    "category": self.categories[self.labels[i]],
                    "snippet": self.snippets[i],
                }
                for rank, (d, i) in enumerate(zip(distances[0], ids[0]), 1)
                if i >= 0
            ],
        }

        if compare:
            start = time.perf_counter()
            if mask is None:
                exact = self.flat.search(vector, k)[1]
            else:
                exact = self.flat.search_filtered(vector, k, mask)[1]
            flat_ms = (time.perf_counter() - start) * 1000
            found = {int(i) for i in ids[0] if i >= 0}
            truth = {int(i) for i in exact[0] if i >= 0}
            response["flat_ms"] = flat_ms
            response["speedup"] = flat_ms / max(hnsw_ms, 1e-6)
            response["overlap"] = len(found & truth) / max(len(truth), 1)
        return response


def load_engine(rebuild):
    if not rebuild:
        try:
            return Engine()
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            print(f"cannot load saved index ({error}), building")
    build()
    return Engine()


def show(engine, args, query):
    try:
        r = engine.search(query, args.k, args.ef, args.category, args.compare_flat)
    except ValueError as error:
        print(f"error: {error}")
        return
    print(f"\nquery: {query}")
    if args.category:
        print(f"category: {args.category} ({r['selectivity']:.2f}% of documents)")
    print(f"embed {r['embed_ms']:.2f} ms | HNSW {r['hnsw_ms']:.3f} ms", end="")
    if args.compare_flat:
        print(f" | Flat {r['flat_ms']:.3f} ms | speedup {r['speedup']:.2f}x | "
              f"top-{args.k} overlap {r['overlap']:.2f}", end="")
    print()
    for item in r["results"]:
        print(f"{item['rank']:>2}. doc {item['id']}  sim {item['similarity']:.4f}  "
              f"[{item['category']}]")
        print(f"    {item['snippet'][:160]}")


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VectorForge Semantic Search</title>
<style>
:root { --bg:#f6f7f9; --card:#fff; --text:#1c2330; --muted:#667085; --line:#d9dee7; --accent:#2563eb; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#10141b; --card:#191f29; --text:#e6e9ef; --muted:#98a2b3; --line:#2c3443; --accent:#60a5fa; }
}
body { margin:0; background:var(--bg); color:var(--text); font:15px/1.5 system-ui, sans-serif; }
main { max-width:860px; margin:0 auto; padding:24px 16px; }
h1 { margin:0; font-size:24px; }
.muted { color:var(--muted); font-size:13px; }
.panel, .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; margin-top:12px; }
.row { display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-top:10px; }
input, select, button { font:inherit; color:inherit; background:var(--card); border:1px solid var(--line); border-radius:6px; padding:6px 10px; }
#query { flex:1; min-width:200px; }
button { cursor:pointer; }
#go { background:var(--accent); border-color:var(--accent); color:#fff; }
.stats { display:flex; flex-wrap:wrap; gap:18px; }
[hidden] { display:none !important; }
.badge { border:1px solid var(--accent); color:var(--accent); border-radius:999px; padding:0 8px; font-size:12px; }
.bar { height:6px; background:var(--line); border-radius:3px; margin:8px 0; }
.bar div { height:6px; background:var(--accent); border-radius:3px; }
.card p { margin:0; overflow-wrap:anywhere; }
</style>
</head>
<body>
<main>
<h1>VectorForge Semantic Search</h1>
<div class="muted" id="meta">Loading...</div>
<div class="panel">
  <div class="row">
    <input id="query" placeholder="Search 20 Newsgroups by meaning" maxlength="2000">
    <button id="go">Search</button>
  </div>
  <div class="row" id="samples"></div>
  <div class="row">
    <label>Category <select id="category"><option value="">All categories</option></select></label>
    <label>Top-K <select id="k"><option>3</option><option selected>5</option><option>10</option><option>20</option></select></label>
    <label>ef_search <input type="range" id="ef" min="16" max="512" step="16" value="64"> <span id="efv">64</span></label>
    <label><input type="checkbox" id="compare" checked> Compare with exact brute-force</label>
  </div>
</div>
<div class="panel stats" id="stats" hidden></div>
<div id="results"></div>
</main>
<script>
const $ = id => document.getElementById(id);
const add = (parent, tag, text, cls) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  parent.appendChild(node);
  return node;
};
for (const [label, text] of [
  ["Space exploration", "satellite orbit and space shuttle mission"],
  ["Cryptography", "public key encryption algorithm"],
  ["Graphics hardware", "opengl 3d rendering graphics card"],
  ["Medical diagnosis", "symptoms and diagnosis of a chronic illness"]]) {
  add($("samples"), "button", label).onclick = () => { $("query").value = text; search(); };
}
fetch("/api/meta").then(r => r.json()).then(m => {
  $("meta").textContent = m.documents.toLocaleString() + " documents, " + m.dim +
    " dimensions. Index loaded from disk: HNSW " + m.hnsw_load_ms.toFixed(1) +
    " ms, Flat " + m.flat_load_ms.toFixed(1) + " ms.";
  for (const c of m.categories) add($("category"), "option", c.name + " (" + c.count + ")").value = c.name;
});
let latest = 0;
async function search() {
  const query = $("query").value.trim();
  if (!query) return;
  const ticket = ++latest;
  const params = new URLSearchParams({ q: query, k: $("k").value, ef: $("ef").value,
    category: $("category").value, compare: $("compare").checked ? "1" : "0" });
  const stats = $("stats"), results = $("results");
  let data;
  try {
    const response = await fetch("/api/search?" + params);
    data = await response.json();
  } catch (error) {
    data = { error: "Cannot reach the server" };
  }
  if (ticket !== latest) return;
  stats.replaceChildren();
  results.replaceChildren();
  stats.hidden = false;
  if (data.error) { add(stats, "span", data.error); return; }
  const values = [["Embed", data.embed_ms.toFixed(1) + " ms"], ["HNSW", data.hnsw_ms.toFixed(3) + " ms"],
    ["Filter selectivity", data.selectivity.toFixed(1) + "%"]];
  if (data.flat_ms !== undefined) values.push(["Flat", data.flat_ms.toFixed(3) + " ms"],
    ["Speedup", data.speedup.toFixed(2) + "x"], ["Top-K agreement", (data.overlap * 100).toFixed(0) + "%"]);
  for (const [name, value] of values) {
    const box = add(stats, "div");
    add(box, "div", name, "muted");
    add(box, "strong", value);
  }
  for (const item of data.results) {
    const card = add(results, "div", undefined, "card");
    const head = add(card, "div", undefined, "row");
    add(head, "strong", "#" + item.rank);
    add(head, "span", item.category, "badge");
    add(head, "span", "doc " + item.id + ", similarity " + item.similarity.toFixed(4), "muted");
    const fill = add(add(card, "div", undefined, "bar"), "div");
    fill.style.width = Math.max(0, Math.min(1, item.similarity)) * 100 + "%";
    add(card, "p", item.snippet || "(empty)");
  }
}
$("go").onclick = search;
$("query").onkeydown = e => { if (e.key === "Enter") search(); };
$("ef").oninput = () => $("efv").textContent = $("ef").value;
</script>
</body>
</html>
"""


def serve(engine, host, port):
    worker = ThreadPoolExecutor(max_workers=1)
    worker.submit(engine.search, "warmup", compare=True).result()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="application/json"):
            payload = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            url = urlparse(self.path)
            params = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/":
                self.reply(200, PAGE, "text/html")
            elif url.path == "/api/meta":
                self.reply(200, json.dumps(engine.info()))
            elif url.path == "/api/search":
                try:
                    job = worker.submit(
                        engine.search, params.get("q", ""), int(params.get("k", 5)),
                        int(params.get("ef", 64)), params.get("category") or None,
                        params.get("compare") == "1")
                    self.reply(200, json.dumps(job.result()))
                except ValueError as error:
                    self.reply(400, json.dumps({"error": str(error)}))
            else:
                self.reply(404, json.dumps({"error": "not found"}))

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer((host, port), Handler) as server:
        print(f"serving on http://{host}:{port} (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description="Semantic search over 20 Newsgroups")
    parser.add_argument("--query")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--ef", type=int, default=64)
    parser.add_argument("--category")
    parser.add_argument("--compare-flat", action="store_true")
    parser.add_argument("--list-categories", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")

    engine = load_engine(args.rebuild)
    print(f"loaded {len(engine.labels)} documents x {engine.hnsw.dim}D: "
          f"HNSW {engine.hnsw_ms:.1f} ms, Flat {engine.flat_ms:.1f} ms, "
          f"metadata {engine.meta_ms:.1f} ms")

    if args.list_categories:
        for name, count in zip(engine.categories, engine.counts):
            print(f"{name:28}{count:>6}")
        if not (args.query or args.serve or args.interactive):
            return

    if args.serve:
        serve(engine, args.host, args.port)
        return

    if args.query:
        engine.search("warmup", compare=True)
        show(engine, args, args.query)
    if args.interactive or not args.query:
        engine.search("warmup", compare=True)
        print("type a query, or an empty line to quit")
        while True:
            try:
                query = input("search> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not query:
                break
            show(engine, args, query)


if __name__ == "__main__":
    main()