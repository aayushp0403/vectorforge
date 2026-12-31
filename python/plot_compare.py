import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"flat": "tab:blue", "hnsw": "tab:green", "ivfpq": "tab:purple"}
NAMES = {"vectorforge": "VectorForge", "faiss": "FAISS"}
INDEXES = {"flat": "Flat", "hnsw": "HNSW", "ivfpq": "IVF-PQ"}

source = Path(sys.argv[1])
series = defaultdict(list)
count = 0
with open(source, newline="") as f:
    for row in csv.DictReader(f):
        count = int(row["count"])
        series[(row["library"], row["index"])].append(
            (float(row["recall_at_10"]), float(row["qps"])))

plt.figure(figsize=(9, 6))
for (library, index), points in series.items():
    recall, qps = zip(*points)
    ours = library == "vectorforge"
    plt.plot(recall, qps, "-" if ours else "--", color=COLORS[index],
             marker="o" if ours else "s", label=f"{NAMES[library]} {INDEXES[index]}")

if count == 1_000_000:
    title = "SIFT1M (1M x 128D, L2, 1 thread): VectorForge vs FAISS 1.16.1"
else:
    title = f"SIFT ({count:,} x 128D, L2, 1 thread): VectorForge vs FAISS 1.16.1"

plt.xlabel("Recall@10")
plt.ylabel("Queries per second (log scale)")
plt.yscale("log")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.title(title)
plt.savefig(source.with_suffix(".png"), dpi=150, bbox_inches="tight")
print(f"saved {source.with_suffix('.png')}")