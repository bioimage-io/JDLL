"""Verify and summarize the standalone 3D geometry benchmark."""
import argparse
import csv
import math
import statistics
from pathlib import Path


METHODS = [m + "-" + selector for m in "FAEBCDKH" for selector in ("greedy", "swap")
           if m != "F" or selector == "greedy"]
CASES = [(4096, "regions512"), (4096, "regions256"), (10000, "regions512"),
         (10000, "regions256"), (4096, "uniform")]
NAMES = ["4K, 10 large", "4K, 30 small", "10K, 10 large", "10K, 30 small", "4K, uniform"]


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def save(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(raw, output, machine, half_diameter=False):
    all_rows, by_method, heaps = [], {}, []
    for method in METHODS:
        with (raw / (method + ".csv")).open(newline="") as file:
            rows = [{k: (v if k in {"variant", "family"} else float(v) if k.endswith("Ms") else int(v))
                     for k, v in r.items()} for r in csv.DictReader(file)]
        by_method[method] = rows
        all_rows.extend(rows)
        heaps.append(dict(variant=method, peakHeapPoolsBytes=int((raw / (method + "-heap.txt")).read_text())))
        expected = {(width, family, seed) for width, family in CASES for seed in range(20)}
        expected.update((width, "known" + str(count), seed) for width in (4096, 10000)
                        for count in range(14, 22) for seed in range(20))
        assert len(rows) == 420 and {(r["width"], r["family"], r["seed"]) for r in rows} == expected
        for r in rows:
            assert r["variant"] == method and r["windows"] == r["train"] + r["val"]
            assert r["windows"] <= r["eligible"] <= r["unique"] and (r["val"] == 0 or r["train"] >= 15)
            if r["family"] == "uniform":
                assert r["objects"] == 2000 and r["windows"] <= 169
            elif r["optimum"]:
                assert r["windows"] <= r["optimum"] == int(r["family"][5:])
            else:
                base = 560 if r["family"] == "regions512" else 210
                assert r["objects"] == base + 130 + (r["seed"] % 2) * 10
    for method in "AEBCDKH":
        for a,b in zip(by_method[method+"-greedy"],by_method[method+"-swap"]):
            assert all(a[k] == b[k] for k in ("width","family","seed","objects","eligible","unique"))
    best = {}
    for r in all_rows:
        k = r["width"],r["family"],r["seed"]
        best[k] = max(best.get(k, 0),r["windows"])
    timing, counts, misses, certified, sparse = [], [], [], [], []
    for method, rows in by_method.items():
        known = [r for r in rows if r["optimum"]]
        uniform = [r for r in rows if r["family"] == "uniform"]
        certified.append([method, sum(r["optimum"] == r["windows"] for r in known),
                          sum(r["optimum"]-r["windows"] for r in known),
                          sum(r["optimum"] >= 16 and r["val"] == 0 for r in known),
                          sum(r["optimum"] == 16 and r["val"] == 0 for r in known),
                          sum(r["windows"] == 169 for r in uniform)])
        cells, gaps = [], []
        for width, family in [*CASES, (4096,"known"), (10000,"known")]:
            group = [r for r in rows if r["width"] == width and
                     (r["family"] == family or family == "known" and r["optimum"])]
            stats = dict(variant=method,width=width,family=family,runs=len(group))
            for key in ("genMs","selectMs","totalMs","bytes","unique","eligible","windows","coverage"):
                values = sorted(r[key] for r in group)
                stats[key+"Median"] = round(statistics.median(values),4)
                stats[key+"P95"] = values[math.ceil(.95*len(values))-1]
                stats[key+"Max"] = values[-1]
            timing.append(stats)
            if family == "known":
                continue
            count = statistics.mean(r["windows"] for r in group)
            cells.append(f'{count:.2f} / {stats["totalMsMedian"]:.2f}')
            diffs = [best[width,family,r["seed"]]-r["windows"] for r in group]
            gaps.append(f"{statistics.mean(diffs):.2f} / {max(diffs)}")
            if method == "H-swap" and family != "uniform":
                values = [NAMES[CASES.index((width,family))]]
                for side in ("train","val"):
                    total = sum(r[side] for r in group)
                    isolated = sum(r["isolated"+side.title()] for r in group)
                    values.append(f"{isolated:,} / {total:,} ({100*isolated/total:.1f}%)")
                sparse.append(values)
        counts.append([method,*cells])
        misses.append([method,*gaps])
    output.mkdir(parents=True,exist_ok=True)
    save(output/"runs.csv",all_rows)
    save(output/"timings.csv",timing)
    save(output/"memory.csv",heaps)
    sections = [
        "# 3D window proposal benchmark results" + (" with 32 × 32 × 4 objects" if half_diameter else ""),
        f"420 independent volume fixtures, 20 seeds per configuration, 15 variants and 6,300 measured plans. "
        f"{machine}. Each variant ran in its own warmed JVM with a single planning thread, serial GC and a "
        "32–256 MiB heap. Five extra seeds warmed three fixture families. All candidate layouts ran to completion.",
        "## Certified counts and usable validation",
        "The 320 known-answer volumes have proven optima from 14 through 21. Exactly 240 permit validation, "
        "including 40 with exactly 16 windows. For the 20 uniform volumes, finding 169 reaches the geometric upper bound.",
        table(["Variant","Exact / 320","Total windows missed","Missed holdouts / 240","Missed at 16 / 40","Uniform at 169 / 20"],certified),
        "## Selected windows and planning time",
        "Each cell gives the mean number of independent windows and the median total planning time in milliseconds over 20 volumes. "
        "Each volume has 50 slices. The large fields are 512 × 512 × 32 and the small fields are 256 × 256 × 16.",
        table(["Variant",*NAMES],counts),
        "## Paired deficits",
        "Each cell gives the mean and worst number of windows below the best layout found on the same volume. "
        "On clustered inputs these deficits are lower bounds on the number missed. The unrestricted optimum is unknown.",
        table(["Variant",*NAMES],misses),
        "## Sparse windows within individual volumes",
        "For H with exchanges, each numerator counts windows containing one complete scattered annotation with no other "
        "annotation intersecting the window. Denominators sum the corresponding training or validation windows over "
        "20 independently split volumes. Unmarked objects were not simulated.",
        table(["Volume","Training","Validation"],sparse),
        "## Raw measurements",
        "[Per-volume counts, allocations and timings](results/runs.csv), [median, P95 and maximum timing and coverage](results/timings.csv), "
        "and [per-variant JVM heap-pool peaks](results/memory.csv). Heap-pool peaks are summed over the run and include the harness. "
        "The planning time excludes fixture generation, independent verification, voxel IO and model training."
    ]
    if half_diameter:
        sections.insert(1, "The same seeded positions, IDs and counts as in the [original experiment](../RESULTS.md) "
                           "are paired with voxel radii 16 × 16 × 2. Halving all three diameters reduces the "
                           "volume per object eightfold. Original face-touching objects have moved inward relative "
                           "to the faces by 16 voxels in XY or two voxels in Z as their extents shrink. "
                           "Patches remain 256 × 256 × 32 and each volume has 50 slices.")
    (output.parent/"RESULTS.md").write_text("\n\n".join(sections)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--machine",required=True)
    parser.add_argument("--half-diameter", action="store_true")
    args = parser.parse_args()
    summarize(args.raw,args.output,args.machine,args.half_diameter)
