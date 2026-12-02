"""Verify paired measurements and write the benchmark tables. Uses the standard library."""
import argparse
import csv
import math
import statistics
from pathlib import Path


VARIANTS = [m + "-" + s for m in "FAEBCDKH" for s in ("greedy", "swap") if m != "F" or s == "greedy"]
CASES = [(4096, "regions512"), (4096, "regions256"), (10000, "regions512"),
         (10000, "regions256"), (4096, "uniform")]
HEADERS = ["4K, 10 large", "4K, 30 small", "10K, 10 large", "10K, 30 small", "4K, uniform"]


def load(path):
    with path.open(newline="") as src:
        rows = list(csv.DictReader(src))
    for row in rows:
        for key, value in row.items():
            if key not in {"family", "heldFamily"}:
                row[key] = float(value) if key.endswith("Ms") else int(value)
    return rows


def save(path, rows):
    with path.open("w", newline="") as dest:
        writer = csv.DictWriter(dest, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in
                     [headers, ["---"] * len(headers), *rows])


def median(rows, key):
    return statistics.median(row[key] for row in rows)


def average(rows, key):
    return statistics.mean(row[key] for row in rows)


def percent(part, total):
    return f"{100 * part / total:.1f}%"


def single_slide_section(rows):
    results = []
    for (width, family), label in zip(CASES[:4], HEADERS[:4]):
        group = [r for r in rows if r["width"] == width and r["family"] == family]
        assert len({r["seed"] for r in group}) == 20
        values = [label]
        for side in ("train", "val"):
            total = sum(r[side] for r in group)
            isolated = sum(r["isolated" + side.title()] for r in group)
            values.append(f"{isolated:,} / {total:,} ({percent(isolated, total)})")
        results.append(values)
    return "\n\n".join(["## Sparse windows when each image supplies its own split",
                         "For H-swap, each slide was planned and split independently. Each row sums "
                         "counts across 20 independent slides. A window qualifies if it contains one full "
                         "scattered annotation and no other annotation intersects it.",
                         table(["Slide layout", "Isolated / training windows", "Isolated / validation windows"],
                               results)])


def summarize(raw, output, machine, half_diameter=False):
    output.mkdir(parents=True, exist_ok=True)
    slides, sets, heaps = {}, {}, []
    for v in VARIANTS:
        slides[v] = load(raw / (v + ".csv"))
        sets[v] = load(raw / (v + "-sets.csv"))
        heaps.append(dict(variant=v, peakHeapPoolsBytes=int((raw / (v + "-heap.txt")).read_text())))
        assert len(slides[v]) == 420 and len(sets[v]) == 20
        assert len({(r["family"], r["width"], r["seed"]) for r in slides[v]}) == 420
        for r in slides[v]:
            assert r["train"] + r["val"] == r["windows"] and (r["val"] == 0 or r["train"] >= 15)
            assert r["windows"] <= r["eligible"] <= r["unique"]
            if r["family"].startswith("regions"):
                base = 560 if r["family"] == "regions512" else 420
                assert r["objects"] == base + 130 + 10 * (r["seed"] % 2)
            elif r["family"] == "uniform":
                assert r["objects"] == 2000 and r["windows"] <= 169
        for r in sets[v]:
            four = [s for s in slides[v] if s["seed"] == r["seed"] and s["family"].startswith("regions")]
            assert r["windows"] == sum(s["windows"] for s in four)
            held = next(s for s in four if s["width"] == r["heldWidth"] and s["family"] == r["heldFamily"])
            assert r["val"] == held["windows"] and r["train"] >= 15
    for method in "AEBCDKH":
        for greedy, swap in zip(slides[method + "-greedy"], slides[method + "-swap"]):
            assert all(greedy[k] == swap[k] for k in ("family", "width", "seed", "objects", "unique", "eligible"))
    save(output / "runs.csv", [dict(variant=v, **r) for v in VARIANTS for r in slides[v]])
    save(output / "four-image-splits.csv", [dict(variant=v, **r) for v in VARIANTS for r in sets[v]])
    save(output / "memory.csv", heaps)
    paired = {}
    for rows in slides.values():
        for r in rows:
            k = r["width"], r["family"], r["seed"]
            paired[k] = max(paired.get(k, 0), r["windows"])

    text = [
        "# Region proposal benchmark results" + (" with 32-pixel disks" if half_diameter else ""),
        f"Each of the {len(VARIANTS)} variants saw the same 420 slides ({len(VARIANTS)*420:,} timed plans). Each used its own "
        f"JVM with a single planning thread on {machine}, serial GC, "
        "32–256 MiB heap. Five seeds in each of three families warmed the JVM before measurement. "
        "Each reported timing sample is one plan on one placement. P95 uses nearest rank. "
        "The four-source allocation was checked separately. Its bookkeeping is outside the slide timings.",
        "## Certified answers",
        "There are 320 known-answer slides, 160 of each size. Of these, 240 permit validation and 40 "
        "sit exactly at 15 + 1. The uniform control has 20 additional slides. An eligible layout "
        "with 169 windows on a 4096² slide certifies the geometric maximum.",
    ]
    if half_diameter:
        text.insert(1, "The original object centers, IDs, 64-pixel lattice, counts and placement seeds "
                       "are paired with the [64-pixel-diameter results](../RESULTS.md). Only the disk diameter "
                       "used for planning and scoring changes, from 64 to 32. The main annotated regions "
                       "have 17.2% disk area coverage, down from 68.7%. Former edge-touching disks now sit "
                       "16 pixels inward. Each certified group can still supply at most one independent window.")
    certified = []
    for v, rows in slides.items():
        k = [r for r in rows if r["optimum"]]
        u = [r for r in rows if r["family"] == "uniform"]
        certified.append([v, sum(r["windows"] == r["optimum"] for r in k),
                          sum(r["optimum"] - r["windows"] for r in k),
                          sum(r["optimum"] >= 16 and r["val"] == 0 for r in k),
                          sum(r["optimum"] == 16 and r["val"] == 0 for r in k),
                          sum(r["windows"] == 169 for r in u)])
    text.append(table(["Variant", "Exact / 320", "Total windows missed", "Missed holdouts / 240",
                       "Missed at 16 / 40", "Uniform exact / 20"], certified))
    text.extend(["## Window count and runtime", "Each entry gives **mean selected windows / median "
                 "milliseconds** across 20 placements. Counts are means so small paired differences remain visible."])
    timing_rows, size_rows, gaps, controls = [], [], [], []
    for v, rows in slides.items():
        cells, gapcells = [], []
        for width, family in CASES + [(4096, "known"), (10000, "known")]:
            group = [r for r in rows if r["width"] == width and
                     (r["family"] == family or family == "known" and r["optimum"])]
            timing = dict(variant=v, width=width, family=family, slides=len(group))
            for key in ["genMs", "selectMs", "totalMs", "bytes", "unique", "eligible", "coverage", "windows"]:
                nums = sorted(r[key] for r in group)
                for name, value in [("Median", statistics.median(nums)), ("P95", nums[math.ceil(.95 * len(nums))-1]),
                                    ("Max", nums[-1])]:
                    timing[key + name] = round(value, 4)
            timing_rows.append(timing)
            if family == "known":
                continue
            cells.append(f'{average(group, "windows"):.2f} / {median(group, "totalMs"):.2f}')
            diffs = [paired[width, family, r["seed"]] - r["windows"] for r in group]
            gapcells.append(f'{statistics.mean(diffs):.2f} / {max(diffs)}')
        size_rows.append([v] + cells)
        gaps.append([v] + gapcells[:4])
        u = [r for r in rows if r["family"] == "uniform"]
        controls.append([v, f'{average(u, "coverage"):.1f}', f'{median(u, "eligible"):.0f}',
                         f'{median(u, "genMs"):.2f}', f'{median(u, "selectMs"):.2f}'])
    save(output / "timings.csv", timing_rows)
    text.append(table(["Variant"] + HEADERS, size_rows))
    text.extend(["## How many windows did each method leave on the table?",
                 "For each clustered slide subtract the method's count from the best observed count on "
                 "that same slide. Each entry is **mean deficit / largest deficit**. Unlike the certified tests, "
                 "the optimum here can exceed the best solution found by all methods.",
                 table(["Variant"] + HEADERS[:4], gaps)])
    text.extend(["## The uniformly annotated control",
                 "All 2,000 objects participate in scoring. Coverage is the mean number fully contained in the "
                 "selected windows. Objects in the buffer or crossing a core boundary do not contribute to this count.",
                 table(["Variant", "Complete objects covered", "Median eligible candidates",
                        "Median generation ms", "Median selection and split ms"], controls)])
    text.append(single_slide_section(slides["H-swap"]))
    text.extend(["## Supplementary check with one whole validation image out of four",
                 "All 20 four-image datasets per variant admitted a whole validation image. The table counts "
                 "windows with exactly one complete scattered annotation, as a percentage of the windows on that side "
                 "pooled across runs. The stricter last columns also require that no other annotated disk intersects "
                 "the window. Unannotated cells were not simulated. These figures cannot measure false negatives."])
    totals = []
    for v, rows in sets.items():
        s = {k:sum(r[k] for r in rows) for k in ("train","val","sparseTrain","sparseVal","isolatedTrain","isolatedVal")}
        totals.append([v, f'{s["train"]/20:.1f} + {s["val"]/20:.1f}', percent(s["sparseTrain"],s["train"]),
                       percent(s["sparseVal"],s["val"]), percent(s["isolatedTrain"],s["train"]),
                       percent(s["isolatedVal"],s["val"])])
    text.append(table(["Variant","Mean train + val","Train, one complete","Val, one complete",
                       "Train, fully isolated","Val, fully isolated"], totals))
    text.extend(["## Files and checks",
                 "Raw [per-slide measurements](results/runs.csv), [four-image allocations](results/four-image-splits.csv), "
                 "[timing distributions](results/timings.csv) and [heap-pool peaks](results/memory.csv). "
                 "The timing distributions also give median/P95/maximum candidate counts, coverage and thread-allocated bytes.",
                 "Independent full scans of the annotations checked containment counts, boundary intersections and "
                 "instance isolation across splits. Every selected pair was checked for buffered overlap. "
                 "The generator checked disk separation, known-answer witnesses and bounds. A three-window regression "
                 "case checks that a blocked greedy solution can exchange one middle window for two outer windows.",
                 "All slides use disks at one reference scale. Cluster interiors use randomly occupied lattice slots. "
                 "The known-answer suite deliberately includes two difficult far borders per slide. "
                 "Runtime excludes IO and training. These numbers characterize this planning prototype on the stated CPU."])
    (output.parent / "RESULTS.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--machine", required=True, help="Operating system, processor and measured JDK")
    parser.add_argument("--half-diameter", action="store_true")
    args = parser.parse_args()
    summarize(args.raw, args.output, args.machine, args.half_diameter)
