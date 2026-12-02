"""Summarize observed patches without averaging per-image quantiles."""
from collections import defaultdict
from pathlib import Path
import csv
import gzip
import sys

import numpy as np


PROFILES = ("32", "16", "uniform")
STAGES = ("train_core", "val_core", "train_translated")
QUANTILES = ("p5", "median", "p95")
STATS = ["patches", "empty", "positive_1_to_10", "positive_below_0.1pct", "positive_below_1pct",
         *[f"{unit}_{q}" for unit in ("count", "supervised_pct", "full_pct") for q in QUANTILES],
         "positive_supervised_pct_p5"]
KEYS = ["dim", "profile", "variant", "family", "width", "stage"]
CASES = [("regions512", 4096), ("regions256", 4096), ("regions512", 10000),
         ("regions256", 10000), ("uniform", 4096), ("all_constructed", 0)]


def describe(patches, dim):
    fg = patches[:, 0]
    valid = patches[:, 1]
    size = 256 * 256 * (32 if dim == 3 else 1)
    if not (np.all(fg >= 0) and np.all(fg <= valid) and np.all(valid > 0) and np.all(valid <= size)):
        raise ValueError("Invalid patch counts")
    positive = fg > 0
    percent = 100.0 * fg / valid
    values = [len(fg), int(np.sum(~positive)), int(np.sum(positive & (fg <= 10))),
              int(np.sum(positive & (percent < 0.1))), int(np.sum(positive & (percent < 1)))]
    for data in (fg, percent, (100.0 / size) * fg):
        values.extend(np.quantile(data, (0.05, 0.5, 0.95)).tolist())
    values.append(float(np.quantile(percent[positive], 0.05)) if np.any(positive) else "")
    return dict(zip(STATS, values))


def rate(row, key):
    return 100 * row[key] / row["patches"]


def formatted(x):
    return f"{x:.4f}".rstrip("0").rstrip(".") if 0 < x < 0.1 else f"{x:.2f}"


def triple(row, unit):
    return " / ".join(formatted(row[f"{unit}_{q}"]) for q in QUANTILES)


def label(family, width):
    if family == "all_constructed":
        return "14–21 separated groups, both sizes"
    if family == "uniform":
        return "4,096, 2,000 random objects"
    extent = "10 × 512" if family == "regions512" else "30 × 256"
    return f"{width:,}, {extent} regions"


def audit_lines(out):
    seen = set()
    totals = defaultdict(lambda: [0, 0])
    with gzip.open(out / "per_input_percentiles.csv.gz", "rt", encoding="utf-8", newline="") as f:
        primary = {(r["dim"], r["family"], r["width"], r["seed"]):
                   tuple(int(r[k]) for k in ("patches", "empty", "positive_below_0.1pct"))
                   for r in csv.DictReader(f) if r["profile"] == "uniform" and r["stage"] == "train_translated"}
    with (out / "whole_cells.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            image = (r["dim"], r["family"], r["width"], r["seed"])
            assert image not in seen
            seen.add(image)
            assert primary[image] == tuple(int(r[k]) for k in ("draws", "empty", "positive_below_0.1pct"))
            family = "all_constructed" if r["family"].startswith("known") else r["family"]
            width = 0 if family == "all_constructed" else int(r["width"])
            row = totals[(int(r["dim"]), family, width)]
            low, whole = int(r["positive_below_0.1pct"]), int(r["below_with_whole_cell"])
            assert 0 <= whole <= low
            row[0] += low
            row[1] += whole
    assert len(seen) == len(primary) == 840
    lines = ["", "## Which low-foreground crops still contain a whole cell?", "",
             "For variable-radius images, every positive translated crop below 0.1% was checked against its instance geometry. "
             "A whole cell has every annotated pixel or voxel inside the supervised crop. "
             "Each per-image count of low-foreground draws was independently matched to the primary run.", "",
             "| Dim. | Width and layout | Positive crops below 0.1% | Of these, containing a whole cell | Fraction |",
             "|---|---|---:|---:|---:|"]
    for dim in (2, 3):
        for family, width in CASES:
            low, whole = totals[(dim, family, width)]
            fraction = f"{100 * whole / low:.2f}%" if low else "—"
            lines.append(f"| {dim}D | {label(family, width)} | {low:,} | {whole:,} | {fraction} |")
        clustered = [totals[(dim, family, width)] for family, width in CASES if family.startswith("regions")]
        low, whole = (sum(column) for column in zip(*clustered))
        lines.append(f"| **{dim}D** | **All clustered layouts** | **{low:,}** | **{whole:,}** | **{100 * whole / low:.2f}%** |")
    lines += ["", "Per-image counts for this check are in [whole_cells.csv](whole_cells.csv)."]
    return lines


def markdown(out, result, totals):
    def get(dim, profile, family, width, stage="train_translated"):
        return result[(dim, profile, "H-swap", family, width, stage)]

    lines = ["# Foreground per patch in the low-image-count simulation", "",
             f"The experiment evaluated {totals['plans']:,} plans on {totals['images']:,} image/profile combinations. "
             f"The full method contributed {totals['draws']:,} translated training observations. Each table reports P5 / median / P95 across individual patches. "
             "The percentages use the real supervised area or volume after clipping padding and excluding held-out coordinates. Accepted empty draws are included.",
             "", "## Effect of radius on translated training crops", "",
             "| Dim. | Image width and object layout | XY radius 32 (%) | XY radius 16 (%) | XY radius uniform 8–16 (%) |",
             "|---|---|---:|---:|---:|"]
    for dim in (2, 3):
        for family, width in CASES:
            values = [triple(get(dim, p, family, width), "supervised_pct") for p in PROFILES]
            lines.append(f"| {dim}D | {label(family, width)} | " + " | ".join(values) + " |")
        values = [triple(get(dim, p, "all_clustered", 0), "supervised_pct") for p in PROFILES]
        lines.append(f"| **{dim}D** | **All clustered layouts** | " + " | ".join(values) + " |")
    lines += ["", "## Absolute foreground and the lower tail for the variable-radius simulation", "",
              "Counts are pixels in 2D and voxels in 3D. Each percentage in the last four columns uses all accepted training draws as its denominator. "
              "The three positive low-foreground columns exclude empty draws and overlap with one another.", "",
              "| Dim. | Width and layout | Training draws | Count P5 / median / P95 | Empty | 1–10 pixels or voxels | Positive, <0.1% | Positive, <1% |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for dim in (2, 3):
        for family, width in CASES:
            row = get(dim, "uniform", family, width)
            cells = [f"{rate(row, k):.2f}%" for k in STATS[1:5]]
            counts = " / ".join(f"{row[f'count_{q}']:,.2f}".rstrip("0").rstrip(".") for q in QUANTILES)
            lines.append(f"| {dim}D | {label(family, width)} | {row['patches']:,} | {counts} | " + " | ".join(cells) + " |")
    lines += ["", "## Before and after translation for the variable-radius simulation", "",
              "| Dim. | Width and layout | Fixed training cores (%) | Fixed validation cores (%) | Translated training crops (%) |",
              "|---|---|---:|---:|---:|"]
    for dim in (2, 3):
        for family, width in CASES:
            values = [triple(get(dim, "uniform", family, width, stage), "supervised_pct") for stage in STAGES]
            lines.append(f"| {dim}D | {label(family, width)} | " + " | ".join(values) + " |")
    lines += ["", "The constructed layouts are reported separately because they deliberately isolate small groups. "
              "A crop containing one whole, small cell can have little foreground, particularly in 3D. "
              "Patch foreground fraction measures the amount of target presented to the trainer. Object-level completeness and errors from missing annotations are different measurements.",
              *audit_lines(out), "", "### Reproduction and data", "",
              "The protocol and reproduction command are in [README.md](README.md). "
              "[percentiles.csv](percentiles.csv) gives pooled percentiles and lower-tail counts by planner, geometry, radius and stage. "
              "The extra rows named all_clustered and all_constructed pool the underlying patch observations across their respective layouts. "
              "[Per-image percentiles](per_input_percentiles.csv.gz) cover the full method. "
              "[Per-plan counts and timings](plans.csv.gz) cover all methods. Planner milliseconds exclude raster measurements, fixture generation and training translations.", ""]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def summarize(raw, out):
    result = {}
    totals = defaultdict(int)
    with gzip.open(out / "plans.csv.gz", "wt", encoding="utf-8", newline="") as plans, \
            gzip.open(out / "per_input_percentiles.csv.gz", "wt", encoding="utf-8", newline="") as per_image, \
            (out / "percentiles.csv").open("w", encoding="utf-8", newline="") as pooled:
        image_writer = csv.DictWriter(per_image, fieldnames=[*KEYS, "seed", *STATS])
        image_writer.writeheader()
        pooled_writer = csv.DictWriter(pooled, fieldnames=[*KEYS, *STATS])
        pooled_writer.writeheader()
        plan_writer = None
        for dim in (2, 3):
            for profile in PROFILES:
                prefix = raw / f"{dim}-{profile}"
                data = np.fromfile(prefix.with_suffix(".bin"), dtype=">i4").reshape(-1, 2)
                groups = defaultdict(list)
                cases = defaultdict(set)
                cursor = 0
                with prefix.with_suffix(".csv").open(newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    if plan_writer is None:
                        plan_writer = csv.DictWriter(plans, fieldnames=reader.fieldnames)
                        plan_writer.writeheader()
                    for plan in reader:
                        plan_writer.writerow(plan)
                        variant, family = plan["variant"], plan["family"]
                        width, seed = int(plan["width"]), int(plan["seed"])
                        assert (int(plan["dim"]), plan["profile"]) == (dim, profile)
                        assert seed in range(20) and variant not in cases[(family, width, seed)]
                        cases[(family, width, seed)].add(variant)
                        windows, train, val, draws, empty = (int(plan[k]) for k in ("windows", "train", "val", "draws", "empty"))
                        assert windows == train + val and val == min(max(0, windows-15), max(5, windows//5))
                        assert draws == (20*train if variant == "H-swap" else 0) and 20*empty <= draws
                        assert int(plan["whole"]) + int(plan["outside"]) <= int(plan["objects"])
                        totals["plans"] += 1
                        totals["draws"] += draws
                        for stage, count in zip(STAGES, (train, val, draws)):
                            if count == 0:
                                continue
                            observations = data[cursor:cursor + count]
                            cursor += count
                            assert len(observations) == count
                            assert np.count_nonzero(observations[:, 0] == 0) == (empty if stage == "train_translated" else 0)
                            key = (dim, profile, variant, family, width, stage)
                            groups[key].append(observations)
                            if variant == "H-swap":
                                image_writer.writerow(dict(zip(KEYS, key), seed=seed, **describe(observations, dim)))
                                pool = "all_constructed" if family.startswith("known") else "all_clustered" if family.startswith("regions") else None
                                if pool:
                                    groups[(dim, profile, variant, pool, 0, stage)].append(observations)
                assert cursor == len(data) and len(cases) == 420 and all(len(v) == 15 for v in cases.values())
                totals["images"] += len(cases)
                for key in sorted(groups):
                    stats = describe(np.concatenate(groups[key]), dim)
                    result[key] = stats
                    pooled_writer.writerow(dict(zip(KEYS, key), **stats))
    markdown(out, result, totals)
    print(f"Verified {totals['plans']:,} plans and {totals['draws']:,} translated draws.", flush=True)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), Path(__file__).resolve().parent)
