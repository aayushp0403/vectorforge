import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parents[1] / "benchmarks"
results_path = folder / "results.csv"


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


rows = read(results_path)
flat_qps = {r["count"]: float(r["qps"]) for r in rows if r["index"] == "flat"}
for r in rows:
    r["speedup_vs_flat"] = f"{float(r['qps']) / flat_qps[r['count']]:.3f}"

with open(results_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

SERIES = [("flat", "0", "Flat", "tab:blue"),
          ("hnsw", "100", "HNSW (ef=100)", "tab:green"),
          ("ivf", "16", "IVF-Flat (nprobe=16)", "tab:orange")]
SIZES = [1000, 10000, 50000, 100000]


def pick(index, param, count):
    for r in rows:
        if r["index"] == index and r["param"] == param and int(r["count"]) == count:
            return r
    raise SystemExit(f"missing row: {index} param={param} count={count}")


columns = ["recall_at_10", "avg_ms", "qps", "speedup_vs_flat", "build_s", "index_ram_mb"]
print(f"{'index':6}{'count':>8}" + "".join(f"{c:>17}" for c in columns))
for count in SIZES:
    for index, param, _, _ in SERIES:
        r = pick(index, param, count)
        print(f"{index:6}{count:>8}" + "".join(f"{float(r[c]):>17.5g}" for c in columns))

figure, (latency, cost) = plt.subplots(1, 2, figsize=(15, 6))
memory = cost.twinx()
for index, param, label, color in SERIES:
    points = [pick(index, param, n) for n in SIZES]
    latency.plot(SIZES, [float(p["avg_ms"]) for p in points], marker="o", color=color,
                 label=label)
    cost.plot(SIZES, [float(p["build_s"]) for p in points], marker="o", color=color,
              label=f"{label} build")
    memory.plot(SIZES, [max(float(p["index_ram_mb"]), 0.01) for p in points], "--",
                marker="s", color=color, label=f"{label} memory")
    if index != "flat":
        last = points[-1]
        latency.annotate(f"{float(last['speedup_vs_flat']):.1f}x vs Flat",
                         (SIZES[-1], float(last["avg_ms"])), textcoords="offset points",
                         xytext=(8, -4), color=color)

for axis in (latency, cost):
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Vectors (128D)")
    axis.grid(True, alpha=0.3)
memory.set_yscale("log")
latency.set_xlim(800, 400000)
latency.set_ylabel("Average query latency (ms)")
latency.set_title("Query latency")
latency.legend()
cost.set_ylabel("Build time (s), solid")
memory.set_ylabel("Index memory (MB), dashed")
cost.set_title("Build time and memory")
lines = cost.get_lines() + memory.get_lines()
cost.legend(lines, [line.get_label() for line in lines], fontsize=8)
figure.tight_layout()
figure.savefig(folder / "scaling_tradeoff.png", dpi=150)

quant = {r["index"]: r for r in read(folder / "quant_results.csv")}


def from_quant(key):
    r = quant[key]
    return float(r["vector_mb"]), float(r["recall_at_10"]), float(r["qps"])


def from_results(index, param):
    r = pick(index, param, 100000)
    return float(r["index_ram_mb"]), float(r["recall_at_10"]), float(r["qps"])


POINTS = [
    ("Flat", from_quant("flat"), "o", (-95, -30)),
    ("SQ8", from_quant("sq8"), "o", (-25, -35)),
    ("IVF-PQ m=16", from_quant("ivfpq_m16"), "o", (10, 5)),
    ("IVF-PQ m=32", from_quant("ivfpq_m32"), "o", (10, 5)),
    ("IVF-PQ m=16 + rerank", from_quant("ivfpq_m16_rerank100"), "o", (-130, -15)),
    ("IVF-PQ m=32 + rerank", from_quant("ivfpq_m32_rerank100"), "o", (-120, -55)),
    ("HNSW ef=100", from_results("hnsw", "100"), "s", (20, -35)),
    ("IVF-Flat nprobe=16", from_results("ivf", "16"), "s", (-20, 25)),
]

plt.figure(figsize=(11, 7))
for label, (megabytes, recall, qps), marker, offset in POINTS:
    plt.scatter(megabytes, recall, s=70, marker=marker)
    plt.annotate(f"{label}\n{qps:,.0f} QPS", (megabytes, recall), textcoords="offset points",
                 xytext=offset, fontsize=8, arrowprops={"arrowstyle": "-", "alpha": 0.4})
plt.xscale("log")
plt.xlim(1.5, 200)
plt.ylim(0.2, 1.12)
plt.xlabel("Memory (MB, log scale)")
plt.ylabel("Recall@10")
plt.title("100k x 128D, L2, 1 thread: memory, accuracy and speed")
plt.grid(True, which="both", alpha=0.3)
plt.figtext(0.01, 0.01, "Circles: computed vector storage. Squares: measured process memory. "
            "Rerank includes raw vectors.", fontsize=8)
plt.savefig(folder / "memory_accuracy_speed.png", dpi=150, bbox_inches="tight")
print("saved scaling_tradeoff.png and memory_accuracy_speed.png")