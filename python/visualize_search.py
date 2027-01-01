import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import vectorforge as vf

MAX_POINTS = 5000


def integer(value, low, high, name):
    value = int(value)
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def point(value):
    result = np.asarray(value, dtype=np.float32)
    if result.shape != (2,) or not np.isfinite(result).all() or result.min() < 0 or result.max() > 1:
        raise ValueError("point must be [x, y] with values from 0 to 1")
    return result


class World:
    def __init__(self, points, clusters, seed, m=6, nlist=12):
        self.build(points, clusters, seed, m, nlist)

    def build(self, points, clusters, seed, m, nlist):
        points = integer(points, 10, 3000, "points")
        clusters = integer(clusters, 1, 32, "clusters")
        seed = integer(seed, 0, 2**31 - 1, "seed")
        m = integer(m, 2, 32, "M")
        nlist = integer(nlist, 1, min(64, points), "nlist")

        rng = np.random.default_rng(seed)
        centers = rng.uniform(0.12, 0.88, (clusters, 2))
        data = centers[np.arange(points) % clusters] + rng.normal(0, 0.05, (points, 2))
        data = np.clip(data, 0.01, 0.99).astype(np.float32)

        flat = vf.FlatIndex(2, "l2")
        hnsw = vf.HnswIndex(2, "l2", m=m, ef_construction=64)
        ivf = vf.IvfFlatIndex(2, nlist=nlist, metric="l2")
        ivf.train(data)
        for index in (flat, hnsw, ivf):
            index.add(data)

        self.flat, self.hnsw, self.ivf = flat, hnsw, ivf
        self.points = data.tolist()
        self.config = {"points": points, "clusters": clusters, "seed": seed, "M": m,
                       "nlist": nlist}

    def state(self):
        cells = [0] * len(self.points)
        for cell, ids in enumerate(self.ivf.list_ids()):
            for i in ids:
                cells[i] = cell
        return {
            "points": self.points,
            "deleted": [self.flat.is_deleted(i) for i in range(len(self.flat))],
            "graph": self.hnsw.graph_snapshot(),
            "centroids": self.ivf.centroids().tolist(),
            "cells": cells,
            "active_size": self.flat.active_size,
            "deleted_count": self.flat.deleted_count,
            "config": self.config,
        }

    def trace(self, body):
        algorithm = body.get("algorithm")
        if algorithm not in ("hnsw", "ivf"):
            raise ValueError("algorithm must be hnsw or ivf")
        query = point(body["query"])
        k = integer(body.get("k", 5), 1, 50, "k")

        if algorithm == "hnsw":
            ef = integer(body.get("ef_search", 32), 1, 500, "ef_search")
            trace = self.hnsw.search_trace(query, k, ef)
            start = time.perf_counter()
            self.hnsw.search(query[None], k, ef_search=ef)
        else:
            nprobe = integer(body.get("nprobe", 3), 1, self.config["nlist"], "nprobe")
            trace = self.ivf.search_trace(query, k, nprobe)
            start = time.perf_counter()
            self.ivf.search(query[None], k, nprobe=nprobe)
        latency = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        exact = self.flat.search(query[None], k)[1][0]
        flat_latency = (time.perf_counter() - start) * 1000

        ids = trace.pop("ids").tolist()
        truth = [int(i) for i in exact if i >= 0]
        trace["distances"] = trace["distances"].tolist()
        return {
            **trace,
            "algorithm": algorithm,
            "query": query.tolist(),
            "results": ids,
            "exact": truth,
            "recall": len(set(ids) & set(truth)) / len(truth) if truth else None,
            "brute_evals": self.flat.active_size,
            "latency_ms": latency,
            "flat_latency_ms": flat_latency,
        }

    def add(self, body):
        value = point(body["point"])
        if len(self.points) >= MAX_POINTS:
            raise ValueError("point limit reached, rebuild first")
        new_id = len(self.points)
        for index in (self.flat, self.hnsw, self.ivf):
            index.add(value[None])
        self.points.append(value.tolist())
        return {"id": new_id, "state": self.state()}

    def delete(self, body):
        if "id" in body:
            target = integer(body["id"], 0, len(self.points) - 1, "id")
            if self.flat.is_deleted(target):
                raise ValueError("point is already deleted")
        else:
            nearest = self.flat.search(point(body["point"])[None], 1)[1][0, 0]
            if nearest < 0:
                raise ValueError("no active points left")
            target = int(nearest)
        for index in (self.flat, self.hnsw, self.ivf):
            index.remove(target)
        return {"id": target, "state": self.state()}

    def rebuild(self, body):
        config = {**self.config, **body}
        self.build(config["points"], config["clusters"], config["seed"], config["M"],
                   config["nlist"])
        return {"state": self.state()}


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VectorForge Search Visualizer</title>
<style>
body { margin:0; font:14px/1.5 system-ui, sans-serif; background:#f4f5f7; color:#1c2330; }
main { display:flex; flex-wrap:wrap; gap:16px; padding:16px; }
h1 { margin:0 0 8px; font-size:20px; }
#left { flex:1 1 520px; max-width:760px; }
#side { flex:1 1 300px; max-width:420px; }
canvas { width:100%; aspect-ratio:1; background:#fff; border:1px solid #d9dee7; cursor:crosshair; }
.box { background:#fff; border:1px solid #d9dee7; border-radius:8px; padding:10px; margin-bottom:10px; }
.row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:6px 0; }
button, select, input { font:inherit; }
button.on { background:#2563eb; color:#fff; border:1px solid #2563eb; }
input[type=number] { width:64px; }
#stats div { display:flex; justify-content:space-between; gap:12px; }
</style>
</head>
<body>
<main>
<section id="left">
  <h1>VectorForge Search Visualizer</h1>
  <canvas id="canvas" width="1000" height="1000"></canvas>
</section>
<aside id="side">
  <div class="box">
    <div class="row"><button id="hnsw" class="on">HNSW</button><button id="ivf">IVF-Flat</button></div>
    <div class="row">
      <label><input type="radio" name="mode" value="query" checked> Query</label>
      <label><input type="radio" name="mode" value="add"> Insert point</label>
      <label><input type="radio" name="mode" value="delete"> Delete nearest</label>
    </div>
    <div class="row">
      <label>k <input id="k" type="number" value="5" min="1" max="50"></label>
      <label>ef_search <input id="ef" type="number" value="24" min="1" max="500"></label>
      <label>nprobe <input id="nprobe" type="number" value="3" min="1" max="64"></label>
      <label>Layer <select id="layer"></select></label>
    </div>
  </div>
  <div class="box">
    <div class="row">
      <button id="play">Play</button><button id="back">Step back</button>
      <button id="forward">Step forward</button><button id="end">Jump to end</button>
    </div>
    <div class="row">
      <label>Speed <input id="speed" type="range" min="1" max="60" value="8"></label>
      <button id="random">Random query</button>
    </div>
  </div>
  <div class="box" id="stats"></div>
  <div class="box">
    <div class="row">
      <label>Points <input id="points" type="number"></label>
      <label>Clusters <input id="clusters" type="number"></label>
      <label>M <input id="M" type="number"></label>
      <label>nlist <input id="nlist" type="number"></label>
      <button id="rebuild">Rebuild</button>
    </div>
  </div>
  <div class="box" id="legend"></div>
</aside>
</main>
<script>
const $ = id => document.getElementById(id);
const ctx = $("canvas").getContext("2d");
let state, trace = null, algorithm = "hnsw", step = 0, timer = null, query = null, message = "";

const X = p => 20 + p[0] * 960;
const Y = p => 20 + p[1] * 960;

async function api(path, body) {
  const options = body ? { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body) } : {};
  const data = await (await fetch(path, options)).json();
  if (data.error) throw new Error(data.error);
  return data;
}

async function guard(action) {
  message = "";
  try { await action(); } catch (error) { message = error.message; }
  draw();
}

function total() {
  if (!trace) return 0;
  return trace.algorithm === "hnsw" ? trace.steps.length
    : trace.probed_cells.length + trace.scanned_ids.length;
}

function stop() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "Play";
}

function play() {
  if (!trace) return;
  if (step >= total()) step = 0;
  $("play").textContent = "Pause";
  timer = setInterval(() => {
    step = Math.min(step + 1, total());
    if (step === total()) stop();
    draw();
  }, 1000 / $("speed").value);
}

async function runQuery(animate) {
  if (!query) return;
  stop();
  trace = await api("/api/trace", { algorithm, query, k: +$("k").value,
    ef_search: +$("ef").value, nprobe: +$("nprobe").value });
  step = animate ? 0 : total();
  if (animate) play();
}

function setState(next) {
  state = next;
  for (const key of ["points", "clusters", "M", "nlist"]) $(key).value = state.config[key];
  const chosen = $("layer").value;
  $("layer").replaceChildren(new Option("auto", "auto"));
  for (let l = 0; l <= state.graph.max_level; l++) $("layer").add(new Option(l, l));
  $("layer").value = chosen !== "" && chosen !== "auto" && +chosen <= state.graph.max_level
    ? chosen : "auto";
}

function circle(p, r, fill, stroke, width = 2) {
  ctx.beginPath();
  ctx.arc(X(p), Y(p), r, 0, 2 * Math.PI);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); }
}

function line(a, b, color, width) {
  ctx.beginPath();
  ctx.moveTo(X(a), Y(a));
  ctx.lineTo(X(b), Y(b));
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke();
}

function arrow(a, b, color) {
  line(a, b, color, 4);
  const angle = Math.atan2(Y(b) - Y(a), X(b) - X(a));
  ctx.beginPath();
  ctx.moveTo(X(b), Y(b));
  for (const side of [-0.45, 0.45])
    ctx.lineTo(X(b) - 16 * Math.cos(angle + side), Y(b) - 16 * Math.sin(angle + side));
  ctx.fillStyle = color;
  ctx.fill();
}

function cross(p, color, r = 6, width = 3) {
  ctx.beginPath();
  ctx.moveTo(X(p) - r, Y(p) - r); ctx.lineTo(X(p) + r, Y(p) + r);
  ctx.moveTo(X(p) + r, Y(p) - r); ctx.lineTo(X(p) - r, Y(p) + r);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke();
}

function diamond(p, color, r) {
  ctx.beginPath();
  ctx.moveTo(X(p), Y(p) - r); ctx.lineTo(X(p) + r, Y(p));
  ctx.lineTo(X(p), Y(p) + r); ctx.lineTo(X(p) - r, Y(p));
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
  ctx.strokeStyle = "#111";
  ctx.lineWidth = 2;
  ctx.stroke();
}

const hue = c => `hsl(${(c * 137.5) % 360} 65% 50%)`;

function drawHnsw() {
  const P = state.points, shown = trace && trace.algorithm === "hnsw";
  const steps = shown ? trace.steps.slice(0, step) : [];
  const current = steps[steps.length - 1];
  const layer = $("layer").value !== "auto" ? +$("layer").value : current ? current.layer : 0;
  for (const [a, b] of state.graph.edges_by_layer[layer] || []) line(P[a], P[b], "#d5dae3", 1);

  const visited = new Set(steps.filter(s => s.kind !== "greedy_hop" && s.layer === 0).map(s => s.to));
  P.forEach((p, i) => {
    if (state.deleted[i]) {
      if (visited.has(i)) circle(p, 10, "#fde7c2");
      cross(p, "#8b93a1");
    } else {
      const member = state.graph.levels[i] >= layer;
      circle(p, member ? 6 : 3, visited.has(i) ? "#f59e0b" : member ? "#64748b" : "#cbd5e1");
    }
  });
  for (const s of steps) if (s.kind === "greedy_hop") arrow(P[s.from], P[s.to], "#ea580c");
  if (current) {
    if (current.from >= 0) arrow(P[current.from], P[current.to], "#dc2626");
    circle(P[current.to], 12, null, "#dc2626", 3);
  }
  const entry = state.graph.entry_point;
  if (entry >= 0) {
    ctx.strokeStyle = "#111";
    ctx.lineWidth = 3;
    ctx.strokeRect(X(P[entry]) - 11, Y(P[entry]) - 11, 22, 22);
  }
}

function drawIvf() {
  const P = state.points, shown = trace && trace.algorithm === "ivf";
  const cells = shown ? trace.probed_cells.slice(0, step) : [];
  const scanned = shown ? trace.scanned_ids.slice(0, Math.max(0, step - trace.probed_cells.length)) : [];
  for (const c of cells) {
    line(trace.query, state.centroids[c], hue(c), 3);
    circle(state.centroids[c], 22, null, hue(c), 4);
  }
  P.forEach((p, i) => state.deleted[i] ? cross(p, "#8b93a1") : circle(p, 5, hue(state.cells[i])));
  for (const i of scanned) circle(P[i], 9, null, "#111", 1);
  if (scanned.length && step < total()) circle(P[scanned[scanned.length - 1]], 13, null, "#dc2626", 3);
  state.centroids.forEach((p, c) => diamond(p, hue(c), 11));
}

function stat(name, value) {
  const row = document.createElement("div");
  for (const text of [name, value]) row.appendChild(document.createElement("span")).textContent = text;
  $("stats").appendChild(row);
}

function draw() {
  if (!state) return;
  ctx.clearRect(0, 0, 1000, 1000);
  algorithm === "hnsw" ? drawHnsw() : drawIvf();
  if (trace && step >= total()) {
    for (const i of trace.results) circle(state.points[i], 14, null, "#16a34a", 4);
    ctx.strokeStyle = "#7c3aed";
    ctx.lineWidth = 2;
    for (const i of trace.exact)
      ctx.strokeRect(X(state.points[i]) - 18, Y(state.points[i]) - 18, 36, 36);
  }
  if (query) cross(query, "#dc2626", 12, 5);

  $("stats").replaceChildren();
  stat("Active / deleted", state.active_size + " / " + state.deleted_count);
  if (trace) {
    const saved = trace.brute_evals ? 100 * (1 - trace.distance_evals / trace.brute_evals) : 0;
    stat("Step", step + " / " + total());
    stat("Distance evals vs brute force", trace.distance_evals + " / " + trace.brute_evals);
    stat("Saved", saved.toFixed(1) + "%");
    stat("Recall@K vs exact", trace.recall === null ? "n/a" : trace.recall.toFixed(2));
    stat("Search / Flat", trace.latency_ms.toFixed(3) + " / " + trace.flat_latency_ms.toFixed(3) + " ms");
    if (trace.used_fallback) stat("Mode", "brute-force fallback");
  }
  if (message) stat("Note", message);

  $("legend").textContent = (algorithm === "hnsw"
    ? "Lines: edges of the shown layer. Black square: entry point. Orange arrows: upper-layer hops. " +
      "Orange dots: layer 0 visits. Red: current step. Grey X: deleted (shaded when used as a bridge)."
    : "Colors: IVF cells. Diamonds: centroids. Large rings and lines: probed cells. " +
      "Black rings: scanned points. Grey X: deleted.") +
    " Green rings: returned top-K. Purple squares: exact top-K. Red X: query.";
}

async function loadTrace(animate) { await guard(() => runQuery(animate)); }

for (const name of ["hnsw", "ivf"]) $(name).onclick = () => {
  algorithm = name;
  $("hnsw").className = name === "hnsw" ? "on" : "";
  $("ivf").className = name === "ivf" ? "on" : "";
  stop();
  trace = null;
  draw();
  loadTrace(true);
};

$("canvas").onclick = event => guard(async () => {
  const box = $("canvas").getBoundingClientRect();
  const p = [(event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height]
    .map(v => Math.min(1, Math.max(0, (v * 1000 - 20) / 960)));
  const mode = document.querySelector("input[name=mode]:checked").value;
  if (mode === "query") { query = p; await runQuery(true); return; }
  stop();
  const data = await api("/api/" + mode, { point: p });
  trace = null;
  setState(data.state);
  await runQuery(false);
});

$("random").onclick = () => { query = [Math.random(), Math.random()]; loadTrace(true); };
$("play").onclick = () => { timer ? stop() : play(); draw(); };
$("back").onclick = () => { stop(); step = Math.max(0, step - 1); draw(); };
$("forward").onclick = () => { stop(); step = Math.min(total(), step + 1); draw(); };
$("end").onclick = () => { stop(); step = total(); draw(); };
$("speed").oninput = () => { if (timer) { stop(); play(); } };
$("layer").onchange = draw;
for (const id of ["k", "ef", "nprobe"]) $(id).onchange = () => loadTrace(false);
$("rebuild").onclick = () => guard(async () => {
  stop();
  const data = await api("/api/rebuild", { points: +$("points").value,
    clusters: +$("clusters").value, M: +$("M").value, nlist: +$("nlist").value });
  trace = null;
  setState(data.state);
  await runQuery(false);
});

guard(async () => {
  setState(await api("/api/state"));
  query = [0.5, 0.5];
  await runQuery(false);
});
</script>
</body>
</html>
"""


def serve(world, host, port):
    worker = ThreadPoolExecutor(max_workers=1)
    actions = {"/api/trace": world.trace, "/api/add": world.add,
               "/api/delete": world.delete, "/api/rebuild": world.rebuild}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="application/json"):
            payload = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/":
                self.reply(200, PAGE, "text/html")
            elif self.path == "/api/state":
                self.reply(200, json.dumps(worker.submit(world.state).result()))
            else:
                self.reply(404, json.dumps({"error": "not found"}))

        def do_POST(self):
            action = actions.get(self.path)
            if action is None:
                self.reply(404, json.dumps({"error": "not found"}))
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 65536:
                    raise ValueError("expected a small JSON body")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("expected a JSON object")
                self.reply(200, json.dumps(worker.submit(action, body).result()))
            except (ValueError, TypeError, KeyError, IndexError, OverflowError,
                    RuntimeError) as error:
                self.reply(400, json.dumps({"error": str(error)}))

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer((host, port), Handler) as server:
        print(f"serving on http://{host}:{port} (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description="2D visualizer for HNSW and IVF-Flat search")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--points", type=int, default=240)
    parser.add_argument("--clusters", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    serve(World(args.points, args.clusters, args.seed), args.host, args.port)


if __name__ == "__main__":
    main()