import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

source = Path(sys.argv[1])
series = defaultdict(list)
with open(source) as f:
    for row in csv.DictReader(f):
        series[(row["library"], row["index"])].append(
            (float(row["recall_at_10"]), float(row["qps"])))

plt.figure(figsize=(9, 6))
for (library, index), points in series.items():
    recall, qps = zip(*points)
    style = "-" if library == "vectorforge" else "--"
    plt.plot(recall, qps, style, marker="o", label=f"{library} {index}")

plt.xlabel("Recall@10")
plt.ylabel("Queries per second (1 thread)")
plt.yscale("log")
plt.grid(True, alpha=0.3)
plt.legend()
plt.title(source.stem)
plt.savefig(source.with_suffix(".png"), dpi=150, bbox_inches="tight")
print(f"saved {source.with_suffix('.png')}")