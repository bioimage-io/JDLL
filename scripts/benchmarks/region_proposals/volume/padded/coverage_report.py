"""Verify the paired layouts against the archived baseline and report unique cell coverage."""
import csv
import gzip
import math
import statistics
from collections import defaultdict
from pathlib import Path


MODES = ("earlier","margin","padded")
FAMILIES = [(4096,"regions512","4K, 10 large"),(4096,"regions256","4K, 30 small"),
            (10000,"regions512","10K, 10 large"),(10000,"regions256","10K, 30 small"),
            (4096,"uniform","4K, 2,000 random")]


def key(r):
    return r["variant"], r["family"], int(r["width"]), int(r["seed"])


def load_rows(path):
    with path.open(newline="") as src:
        return [{k: (v if k in {"variant","mode","family"} else float(v) if k.endswith("Ms") else int(v))
                 for k,v in row.items()} for row in csv.DictReader(src)]


def table(headers, rows):
    return "\n".join("| "+" | ".join(map(str,row))+" |" for row in
                     [headers, ["---"]*len(headers), *rows])


def mean(rows, metric):
    return sum(r[metric] for r in rows)/len(rows)


def checks(rows, archive):
    groups = defaultdict(dict)
    for r in rows:
        k = key(r)
        assert r["mode"] not in groups[k]
        groups[k][r["mode"]] = r
        assert r["whole"]+r["partial"]+r["outside"] == r["objects"]
        assert r["windows"] <= r["whole"] <= r["objects"]
        assert r["train"]+r["val"] == r["windows"] and (r["val"] == 0 or r["train"] >= 15)
        assert r["paddedWindows"] <= r["windows"]
        if r["mode"] != "padded":
            assert r["paddedWindows"] == r["zSeparatedPairs"] == 0
        if r["variant"] == "H-swap":
            assert 0 <= r["jitterRecovered"] <= r["outside"]
        else:
            assert r["jitterRecovered"] == -1
    with archive.open(newline="") as src:
        old = {key(r):r for r in csv.DictReader(src)}
    assert len(groups) == len(old) == 6300 and groups.keys() == old.keys()
    for k,modes in groups.items():
        assert set(modes) == set(MODES)
        baseline = modes["earlier"]
        for field in ("objects","unique","eligible","windows","train","val","swaps"):
            assert int(old[k][field]) == baseline[field], (k,field)
        assert int(old[k]["coverage"]) == baseline["whole"]
        for r in modes.values():
            assert r["outside"] == baseline["outside"] - r["recovered"] + r["lost"]
            assert r["objects"] == baseline["objects"]


def summarize(raw, root):
    data = {}
    for diameter in (64,32):
        rows = [r for f in sorted(raw.glob(f"{diameter}-*.csv")) for r in load_rows(f)]
        archive_root = root.parent if diameter == 64 else root.parent/"half-diameter"
        checks(rows, archive_root/"results/runs.csv")
        data[diameter] = rows
    rows = data[64]+data[32]
    assert len(rows) == 37800
    with gzip.open(root/"runs.csv.gz","wt",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,rows[0].keys()); writer.writeheader(); writer.writerows(rows)

    metrics = ["objects","windows","train","val","whole","partial","outside","recovered","lost",
               "paddedWindows","zSeparatedPairs"]
    groups=defaultdict(list)
    for r in rows:
        groups[r["diameter"],r["variant"],r["family"],r["width"],r["mode"]].append(r)
    summaries=[]
    for (diameter,variant,family,width,mode),group in sorted(groups.items()):
        assert len(group)==20
        item=dict(diameter=diameter,variant=variant,family=family,width=width,mode=mode,seeds=len(group))
        item.update({k+"Mean":round(mean(group,k),4) for k in metrics})
        item["jitterRecoveredMean"]=round(mean(group,"jitterRecovered"),4) if variant=="H-swap" else ""
        times=sorted(r["totalMs"] for r in group)
        item["planningMsMedian"]=round(statistics.median(times),4)
        item["planningMsP95"]=times[math.ceil(.95*len(times))-1]
        summaries.append(item)
    with (root/"summary.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,summaries[0].keys()); writer.writeheader(); writer.writerows(summaries)

    missing,partition,augment,validation,performance,totals,split=[],[],[],[],[],[],[]
    for d,all_rows in data.items():
        full=[r for r in all_rows if r["variant"]=="H-swap"]
        for width,family,label in FAMILIES:
            old,margin,new=[groups[d,"H-swap",family,width,mode] for mode in MODES]
            arrows=lambda name: f"{mean(old,name):.2f} → {mean(new,name):.2f}"
            old_by_seed={r["seed"]:r["outside"] for r in old}
            reductions=[old_by_seed[r["seed"]]-r["outside"] for r in new]
            missing.append([d,label,f"{mean(old,'objects'):.0f}",
                            *[f"{mean(g,'outside'):.2f}" for g in (old,margin,new)],
                            f"{mean(new,'recovered'):.2f}",f"{mean(new,'lost'):.2f}",
                            f"{sum(x>0 for x in reductions)}/{sum(x==0 for x in reductions)}/{sum(x<0 for x in reductions)}"])
            partition.append([d,label,arrows("whole"),arrows("partial"),arrows("outside"),arrows("windows")])
            augment.append([d,label,arrows("jitterRecovered"),
                            f"{mean(old,'outside')-mean(old,'jitterRecovered'):.2f} → "
                            f"{mean(new,'outside')-mean(new,'jitterRecovered'):.2f}"])
            performance.append([d,label,*[f"{statistics.median(r['totalMs'] for r in g):.1f}" for g in (old,margin,new)],
                                arrows("val"),f"{mean(new,'paddedWindows'):.1f}",f"{mean(new,'zSeparatedPairs'):.1f}"])
            exact=[]
            for group in (old,margin,new):
                exact.append(sum(r["val"]==min(max(0,r["windows"]-15),max(5,r["windows"]//5)) for r in group))
            split.append([d,label,*exact])
        for mode in MODES:
            known=[r for r in full if r["oldOptimum"] and r["mode"]==mode]
            validation.append([d,mode,sum(r["whole"] for r in known),sum(r["partial"] for r in known),
                               sum(r["outside"] for r in known),sum(bool(r["val"]) for r in known),
                               sum(r["windows"]==r["oldOptimum"] for r in known),
                               sum(r["windows"]>r["oldOptimum"] for r in known)])
        for title, predicate in [("80 clustered volumes",lambda r:r["family"].startswith("regions")),
                                 ("20 uniform volumes",lambda r:r["family"]=="uniform"),
                                 ("320 certificate fixtures",lambda r:r["oldOptimum"]>0),
                                 ("All 420 volumes",lambda r:True)]:
            old,margin,new=[[r for r in full if r["mode"]==mode and predicate(r)] for mode in MODES]
            n=sum(r["objects"] for r in old)
            cells=[sum(r["outside"] for r in g) for g in (old,margin,new)]
            totals.append([d,title,f"{n:,}",*[f"{v:,} ({100*v/n:.2f}%)" for v in cells]])
    # Also report the retained winner if the caller compares all separately tested variants.
    winners={}
    for r in rows:
        k=(r["diameter"],r["width"],r["family"],r["seed"],r["mode"])
        score=(r["windows"],bool(r["val"]),r["whole"],r["variant"]=="H-swap")
        if k not in winners or score>winners[k][0]:
            winners[k]=(score,r)
    ensemble=[]
    for d in data:
        for width,family,label in FAMILIES:
            old,new=[[winners[d,width,family,s,m][1] for s in range(20)] for m in ("earlier","padded")]
            ensemble.append([d,label,f"{mean(old,'outside'):.2f}",f"{mean(new,'outside'):.2f}",
                             f"{mean(new,'windows'):.2f}",sum(r["variant"]!="H-swap" for r in new)])
    sections=[
        "# Cells outside the selected 3D cores",
        "All 37,800 plans completed. The results below use the full method with corner placements and local "
        "exchanges (H-swap). The runner repeated all 15 variants at both diameters. Earlier window counts, "
        "full-object coverage and split sizes were checked against all 12,600 archived plans.",
        "## Completely outside before augmentation",
        "Each input group uses 20 placement seeds. Each number is a unique cell ID within a volume. "
        "Diameter is the XY diameter in voxels. The Z diameters are 8 and 4, respectively.",
        table(["Diameter","Inputs","Cells","Earlier, 10%","3%, in bounds","3%, padded"],totals),
        "### Mean cells per individual volume",
        "Recovered counts cells entirely outside the earlier cores that now intersect a core. Lost counts cells "
        "that were visible earlier and are completely outside now. The net decrease is recovered minus lost.",
        table(["Diameter","Layout","Cells","Earlier outside","3% only outside","3% + padding outside",
               "Recovered","Lost","Seeds improved/equal/worse"],missing),
        "## Fully and partially covered",
        "Means per volume. Arrows run from the earlier layout to the padded 3% layout. Partially covered cells "
        "intersect at least one core but are never wholly inside a single core.",
        table(["Diameter","Layout","Whole","Partial only","Outside","Independent cores"],partition),
        "### If all 15 variant outputs are retained",
        "This supplementary comparison retains the largest layout for each independent input across all tested "
        "variants, then prefers a feasible holdout and full-object coverage. H-swap wins exact ties. The outside "
        "count is measured after selection and is never an optimization criterion.",
        table(["Diameter","Layout","Outside, earlier","Outside, padded","Padded windows","Other variant won / 20"],ensemble),
        "## Translation after choosing cores",
        "Twenty sampled translations per training window, at most ±51 XY and ±6 Z. Validation windows stay fixed. "
        "The first column counts initially outside cells that become at least partially visible on an accepted "
        "training draw. The last column counts cells still untouched by either the original selected cores or the sampled "
        "training translations. These are sample means for this schedule.",
        table(["Diameter","Layout","Recovered by translation, earlier → padded","Still untouched, earlier → padded"],augment),
        "## The constructed fixtures",
        "These totals cover 320 volumes per diameter. The original 14–21 window certificates remain valid upper "
        "bounds at full diameter: the largest within-group XY separation of legal origins is 256 < 272 and all "
        "members of a group share one Z center. At half diameter the XY separation can reach 288. The old count "
        "then remains a feasible lower bound for the new geometry, not a proven maximum. No outside cell is "
        "imputed from the window count.",
        table(["Diameter","Geometry","Whole","Partial","Outside","With validation","At old count","Above old count"],validation),
        "## Runtime and source support",
        "Median milliseconds per independent volume on this machine. The clock covers candidate generation, all starts, "
        "local exchanges and split assignment. Cell audits, translation sampling, fixtures and file writes are outside "
        "the timed interval. The last two columns give means for the padded layout. A Z-separated pair overlaps in "
        "buffered XY but is independent in Z.",
        table(["Diameter","Layout","Earlier ms","3% only ms","Padded ms","Val windows, earlier → padded",
               "Windows using padding","Z-separated pairs"],performance),
        "The validation target depends on the selected count. Keeping every intersected instance on a single side can "
        "force a different validation count. Below are the numbers of seeds attaining the exact target out of 20.",
        table(["Diameter","Layout","Earlier","3% only","Padded"],split),
        "[Protocol and reproduction](README.md) · [Per-variant summary CSV](summary.csv) · "
        "[All paired counts and timings, compressed CSV](runs.csv.gz)"]
    (root/"RESULTS.md").write_text("\n\n".join(sections)+"\n",encoding="utf-8")
