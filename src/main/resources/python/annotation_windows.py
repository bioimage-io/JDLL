"""DeepIcy's deterministic annotation-window planner, in YX or ZYX model coordinates."""

import hashlib
import itertools
import math
from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass(frozen=True)
class Window:
    origin: tuple
    classes: frozenset
    whole: int
    foreground: int


@dataclass(frozen=True)
class Layout:
    shape: tuple
    patch: tuple
    stride: tuple
    capacity: int
    windows: tuple


def _candidates(shape, patch, stride, boxes):
    axes = []
    for length, p, s in zip(shape, patch, stride):
        cover_count = (length + p - 1) // p
        cover_extra = cover_count * p - length
        grid_count = (length + s - p + s - 1) // s
        grid_extra = p + (grid_count - 1) * s - length
        extra = max(cover_extra, grid_extra)
        lo, hi = -(extra // 2), length - p + (extra + 1) // 2
        start = -(grid_extra // 2)
        phase = [range(min(hi, start + shift), hi + 1, s) for shift in (0, s // 2)]
        cover = range(-(cover_extra // 2), -(cover_extra // 2) + cover_count * p, p)
        edges = {lo, hi, max(lo, min(hi, 0)), max(lo, min(hi, length - p))}
        ticks = sorted(edges.union(range(start, hi + 1, max(1, s // 2))))
        axes.append((lo, hi, phase, cover, edges, ticks))
    origins = {}
    for phase, bits in enumerate(itertools.product((0, 1), repeat=len(shape))):
        for origin in itertools.product(*(axis[2][b] for b, axis in zip(bits, axes))):
            origins.setdefault(origin, phase)
    cover = set(itertools.product(*(axis[3] for axis in axes)))
    for origin in sorted(cover):
        origins.setdefault(origin, -1)
    for origin in itertools.product(*(axis[5] for axis in axes)):
        if any(o in a[4] for o, a in zip(origin, axes)):
            origins.setdefault(origin, -1)
    widths = tuple(s // 2 for s in stride)
    seeds = {}
    for bounds in boxes:
        center = tuple((a + b - 1) // 2 for a, b in bounds)
        key = tuple(x // w for x, w in zip(center, widths))
        distance = sum(((x - (k * w + w // 2)) / w) ** 2 for x, k, w in zip(center, key, widths))
        if key not in seeds or distance < seeds[key][0]:
            seeds[key] = distance, center, bounds
    for key in sorted(seeds):
        _, center, bounds = seeds[key]
        centered = tuple(c - p // 2 for c, p in zip(center, patch))
        corners = itertools.product(*((a, b - p) for (a, b), p in zip(bounds, patch)))
        for origin in itertools.chain([centered], corners):
            clamped = tuple(min(hi, max(lo, x)) for x, (lo, hi, *_) in zip(origin, axes))
            origins.setdefault(clamped, -1)
    return origins, cover


@njit
def _blocker(i, coordinates, bins, slots, stride):
    z, y, x = bins[i]
    blocker = -1
    for zz in range(z - 1, z + 2):
        for yy in range(y - 1, y + 2):
            for xx in range(x - 1, x + 2):
                other = slots[zz, yy, xx]
                if other >= 0 and np.all(np.abs(coordinates[i] - coordinates[other]) < stride):
                    if blocker >= 0:
                        return -2
                    blocker = other
    return blocker


@njit
def _pack(coordinates, bins, slots_shape, stride, initial):
    """Run one complete greedy start and every improving one-for-two exchange."""
    count = len(coordinates)
    slots = np.full(slots_shape, -1, np.int64)
    selected = np.zeros(count, np.bool_)
    for phase in range(2):
        for i in range(count):
            if selected[i] or (phase == 0 and not initial[i]):
                continue
            if _blocker(i, coordinates, bins, slots, stride) == -1:
                z, y, x = bins[i]
                slots[z, y, x] = i
                selected[i] = True
    while True:
        extremes = np.full((count, 6), -1, np.int64)
        exchanged = False
        for i in range(count):
            if selected[i]:
                continue
            b = _blocker(i, coordinates, bins, slots, stride)
            if b < 0:
                continue
            for j in range(6):
                v = extremes[b, j]
                if v >= 0 and np.any(np.abs(coordinates[v] - coordinates[i]) >= stride):
                    z, y, x = bins[b]
                    slots[z, y, x] = -1
                    selected[b] = False
                    for add in (i, v):
                        z, y, x = bins[add]
                        slots[z, y, x] = add
                        selected[add] = True
                    exchanged = True
                    break
                axis = 2 - j // 2
                if (v == -1 or (j % 2 == 0 and coordinates[i, axis] < coordinates[v, axis])
                        or (j % 2 == 1 and coordinates[i, axis] > coordinates[v, axis])):
                    extremes[b, j] = i
            if exchanged:
                break
        if not exchanged:
            return np.flatnonzero(selected)
        for i in range(count):
            if not selected[i] and _blocker(i, coordinates, bins, slots, stride) == -1:
                z, y, x = bins[i]
                slots[z, y, x] = i
                selected[i] = True


def plan_source(shape, patch, boxes, content, *, semantic=False, check=lambda: None):
    """Plan one source. content(origin) returns (IDs/classes, whole count, foreground).

    The adapter measures content on the actual model grid, after target filters.
    All boxes supplied for seeding are half-open in that same coordinate system.
    """
    shape, patch = tuple(map(int, shape)), tuple(map(int, patch))
    if len(shape) not in (2, 3) or len(shape) != len(patch) or min(shape + patch) < 1:
        raise ValueError(f"Invalid source and model patch dimensions: {shape}, {patch}")
    stride = tuple(p + 2 * ((3 * p + 99) // 100) for p in patch)
    capacity = math.prod(n // s for n, s in zip(shape, stride))
    origins, cover = _candidates(shape, patch, stride, boxes)
    windows = []
    for i, origin in enumerate(origins):
        if i % 64 == 0:
            check()
        classes, whole, area = content(origin)
        if area:
            windows.append(Window(origin, frozenset(classes), int(whole), int(area)))
    if not windows:
        return Layout(shape, patch, stride, capacity, ())

    def order(w):
        y, x = w.origin[-2:]
        z = w.origin[0] if len(shape) == 3 else 0
        return (-len(w.classes), -w.foreground, y, x, z) if semantic else (-w.whole, y, x, z)

    windows.sort(key=order)
    coords = np.array([w.origin if len(shape) == 3 else (0, *w.origin) for w in windows], dtype=np.int64)
    sizes = np.asarray(stride if len(shape) == 3 else (1, *stride))
    bins = (coords - coords.min(axis=0)) // sizes + 1
    slots_shape = tuple(map(int, bins.max(axis=0) + 2))
    phase = np.array([origins[w.origin] for w in windows])
    starts = [np.zeros(len(windows), bool), *(phase == j for j in range(2 ** len(shape))),
              np.array([w.origin in cover for w in windows])]
    best_score, best = (), ()
    for initial in starts:
        check()
        selected = tuple(windows[i] for i in _pack(coords, bins, slots_shape, sizes, initial))
        if semantic:
            score = len(selected), len(set().union(*(w.classes for w in selected))), sum(w.foreground for w in selected)
        else:
            score = len(selected), sum(w.whole for w in selected)
        if score > best_score:
            best_score, best = score, selected
    return Layout(shape, patch, stride, capacity, tuple(sorted(best, key=lambda w: w.origin)))


def validation_target(n):
    return min(max(0, n - 15), max(5, n // 5))


def tie(seed, key):
    return hashlib.sha256(f"{seed}\0{key}".encode()).digest()


class MaskGrid:
    """Source measurements, an invertible model grid and a region-readable mask."""

    def __init__(self, source_id, shape, patch, scale, objects, *, array=None, index=None, plane=None,
                 lookup=None, semantic=False):
        self.source_id, self.plane = source_id, plane
        self.native = np.array(shape, dtype=np.int64)
        self.patch = tuple(map(int, patch))
        self.shape = tuple(np.maximum(1, np.rint(self.native * scale)).astype(int))
        self.zoom = np.asarray(self.shape) / self.native
        self.objects, self.array, self.index = objects, array, index
        self.lookup, self.semantic = lookup, semantic
        self.boxes = {}
        for obj, region in objects.items():
            native = np.array(region.bounds)
            # A source pixel k is sampled when floor((i+.5)/zoom) == k.
            mapped = np.ceil(native * self.zoom[:, None] - .5).astype(int)
            if np.all(mapped[:, 1] > mapped[:, 0]):
                self.boxes[obj] = tuple(map(tuple, mapped))

    def outline(self, origin):
        """Native half-open edges, including any virtual padding."""
        low = np.asarray(origin) / self.zoom
        high = (np.asarray(origin) + self.patch) / self.zoom
        return tuple((float(a), float(b)) for a, b in zip(low, high))

    def axes(self, origin):
        return [np.floor((np.arange(max(0, o), min(n, o + p)) + .5) / s).astype(np.int64)
                for o, p, n, s in zip(origin, self.patch, self.shape, self.zoom)]

    def counts(self, origin):
        axes = self.axes(origin)
        if any(len(a) == 0 for a in axes):
            return {}
        if self.index is not None:
            samples = [np.array([self.plane]), *axes] if self.plane is not None else axes
            return self.index.window_counts(samples, self.lookup if self.semantic else None)
        slices = tuple(slice(a[0], a[-1] + 1) for a in axes)
        pixels = np.asarray(self.array[slices])[np.ix_(*(a - a[0] for a in axes))]
        ids, counts = np.unique(pixels, return_counts=True)
        return dict(zip(ids[ids>0], counts[ids>0]))

    def content(self, origin):
        counts = self.counts(origin)
        ids = counts.keys()
        foreground = sum(counts.values())
        if not foreground:
            return (), 0, 0
        whole = 0 if self.semantic else sum(
            obj in self.boxes and all(o <= a and b <= o + p for o, p, (a, b) in zip(origin, self.patch, self.boxes[obj]))
            for obj in ids)
        return (ids if self.semantic and not getattr(self, "binary", False) else (1,)), whole, foreground

    def small_source_evidence(self):
        labels = set()
        for origin in itertools.product(*(range(0,n,p) for n,p in zip(self.shape,self.patch))):
            labels.update(self.counts(origin))
        return ({1} if labels and getattr(self,"binary",False) else labels), len(labels)


@dataclass(frozen=True)
class Anchor:
    source: str
    plane: object
    origin: tuple
    patch: tuple
    shape: tuple
    native_bounds: tuple
    classes: frozenset
    context: int = 0

    def record(self):
        return dict(source=self.source, plane=self.plane, origin=list(map(int, self.origin)),
                    patch=list(map(int, self.patch)), shape=list(map(int, self.shape)), native_bounds=self.native_bounds,
                    classes=sorted(map(int, self.classes)), context=self.context)


def _overlap(a, b):
    if a.plane != b.plane and (a.plane is None or b.plane is None or
                               abs(a.plane - b.plane) > a.context + b.context):
        return False
    for (x, xx), (y, yy), p, q in zip(a.native_bounds, b.native_bounds, a.patch, b.patch):
        m = ((3 * p + 99) // 100) * (xx - x) / p
        n = ((3 * q + 99) // 100) * (yy - y) / q
        if xx + m <= y - n + 1e-9 or yy + n <= x - m + 1e-9:
            return False
    return True


def allocate(keys, grids_for, *, classes=frozenset(), semantic=False, small=True, seed=42,
             check=lambda: None, run=None, source_paths=None):
    """Reuse an unchanged automatic allocation, including its validated coordinates."""
    if run is None or source_paths is None:
        return _allocate(keys, grids_for, classes=classes, semantic=semantic, small=small, seed=seed, check=check)
    import json
    from pathlib import Path
    from jdll_roi import annotation_source
    try:
        from jdll_training_continuation import original_digest, read_json, source_name
    except ModuleNotFoundError as error:
        if error.name != "jdll_training_continuation":
            raise
        from training_continuation import original_digest, read_json, source_name

    root = Path(getattr(run, "source_root", None) or run.info["dataset"])
    if root.is_file():
        root = root.parent
    def relative(path):
        return source_name(path, root)

    names = {k: relative(source_paths[k][0]) for k in keys}
    by_name = {v:k for k,v in names.items()}
    stamps = {}
    for k in keys:
        check()
        image, mask = source_paths[k]
        mask = annotation_source(mask)
        image_stamp = Path(image).stat()
        stamps[names[k]] = [relative(mask), original_digest(mask), image_stamp.st_size, image_stamp.st_mtime_ns]

    def signature(roles):
        grids = grids_for(tuple(sorted(roles)))
        shapes = {}
        for k in keys:
            shapes[names[k]] = [[[list(map(int,g.native)),list(map(int,g.shape)),list(map(int,g.patch)),
                                  g.plane,getattr(g,"context",0),hashlib.sha256(
                                  np.asarray(getattr(g,"lookup",None) if getattr(g,"lookup",None) is not None else [],dtype="<i8").tobytes()).hexdigest()]
                                  for g in group] for group in grids[k]]
        config = [1, seed, small, semantic, sorted(map(int,classes)), stamps, shapes]
        return hashlib.sha256(json.dumps(config,sort_keys=True,default=int).encode()).hexdigest()

    parent = getattr(run, "parent", None)
    saved = read_json(Path(parent)/"split.json") if parent else {}
    meta = saved.get("planning", {})
    train_names = meta.get("training_sources", ())
    if train_names and set(train_names) <= by_name.keys():
        previous = [by_name[k] for k in train_names]
        if signature(previous) == meta.get("signature"):
            route = saved["route"]
            if route == "whole_small":
                result = tuple([by_name[p[0]] for p in saved[role]] for role in ("train","val"))
            else:
                def restore(r):
                    return Anchor(by_name[r["source"]],r["plane"],tuple(r["origin"]),tuple(r["patch"]),
                                  tuple(r["shape"]),tuple(map(tuple,r["native_bounds"])),frozenset(r["classes"]),r["context"])
                result = tuple([restore(a) for a in saved["windows"][role]] for role in ("train","val"))
            run.window_history = meta, saved["windows"]
            return route, *result
    route, train, val = _allocate(keys, grids_for, classes=classes, semantic=semantic, small=small, seed=seed, check=check)
    roles = tuple(sorted({a.source for a in train})) if route=="windows" else tuple(train)
    if roles:
        windows = {role:[dict(a.record(),source=names[a.source]) for a in group]
                   for role,group in (("train",train),("val",val))} if route=="windows" else {}
        run.window_history = dict(signature=signature(roles),training_sources=sorted(names[k] for k in roles)),windows
    return route, train, val


def _allocate(keys, grids_for, *, classes, semantic, small, seed, check):
    """Fit geometry once per training-source subset. Return route, train and validation.

    grids_for(training_keys) supplies {source: (training_grids, validation_grids)}.
    A source may supply several supervised XY planes. A volume grid is one ZYX entry.
    """
    keys = tuple(sorted(keys))
    if not 1 <= len(keys) <= 5:
        raise ValueError("Annotation windows require one to five original sources")
    plans, geometries = {}, {}

    def grids(training):
        if training not in geometries:
            check()
            geometries[training] = grids_for(training)
        return geometries[training]

    def collect(training, held):
        anchors = {}
        capacity = 0
        for key in keys:
            items = []
            for grid in grids(training)[key][int(key in held)]:
                # The candidate pool depends on source geometry, never its train/val role.
                signature = (key, grid.plane, grid.shape, grid.patch)
                if signature not in plans:
                    layout = plan_source(grid.shape, grid.patch, grid.boxes.values(), grid.content,
                                         semantic=semantic, check=check)
                    plans[signature] = layout
                layout = plans[signature]
                capacity += layout.capacity
                items.extend(Anchor(key, grid.plane, w.origin, grid.patch, grid.shape,
                                    grid.outline(w.origin), w.classes, getattr(grid, "context", 0)) for w in layout.windows)
            anchors[key] = items
        return anchors, capacity

    def categories(items):
        return set().union(*(w.classes for w in items))

    if small and len(keys) in (4, 5):
        eligible = []
        evidence = {}
        for held in keys:
            training = tuple(k for k in keys if k != held)
            views = [grids(training)[k][int(k == held)] for k in keys]
            if not all(len(g) == 1 and g[0].plane is None and len(g[0].shape) == 2 and
                       max(g[0].native) <= 1024 and all(s <= 2*p for s,p in zip(g[0].shape, g[0].patch))
                       and g[0].boxes for g in views):
                continue
            measurements = {}
            for k,group in zip(keys,views):
                g = group[0]
                identity = k,tuple(g.shape),g.patch
                if identity not in evidence:
                    evidence[identity] = g.small_source_evidence()
                measurements[k] = evidence[identity]
            if not all(n for _,n in measurements.values()):
                continue
            test_classes, test_count = measurements[held]
            if semantic:
                if not classes <= set().union(*(measurements[k][0] for k in training)):
                    continue
            elif test_count < 5:
                continue
            eligible.append(((-len(test_classes) if semantic else 0, tie(seed, held)), training, held))
        if eligible:
            _, train, val = min(eligible)
            return "whole_small", list(train), [val]

    whole, shared = [], []
    all_training, _ = collect(keys, ())
    # Each candidate's final training-source membership determines its scale.
    for num in range(len(keys)):
        for group in itertools.combinations(keys, num):
            training = tuple(k for k in keys if k not in group)
            items, capacity = collect(training, group)
            tr = [w for k in training for w in items[k]]
            va = [w for k in group for w in items[k]]
            if capacity < 30 or len(tr) < 15 or not all(items[k] for k in training) or not classes <= categories(tr):
                continue
            target = validation_target(len(tr) + len(va))
            if group and all(items[k] for k in group) and len(va) >= (min(target, 5) if num == 1 else target):
                score = (num != 1, -len(categories(va)), abs(len(va) - target), num, tie(seed, group))
                whole.append((score, tr, va))
            if target and len(va) >= target:
                continue
            for k in training:
                val_items = collect(training, (*group, k))[0][k]
                if not val_items:
                    continue
                # Reserve validation from at most one shared source. Its validation
                # footprint can be wider than its training anchor on the native grid.
                kept, chosen = tr.copy(), va.copy()
                for v in sorted(val_items, key=lambda a: tie(seed, (k, a.plane, a.origin))):
                    remain = [w for w in kept if w.source != k or not _overlap(w, v)]
                    if len(remain) < 15 or not any(w.source == k for w in remain) or not classes <= categories(remain):
                        continue
                    kept = remain
                    chosen.append(v)
                    # A different validation scale can displace several training
                    # windows, or place a new one between them. Budget the actual
                    # compatible locations, preserving the 15 training minimum.
                    if len(chosen) >= validation_target(len(kept) + len(chosen)):
                        break
                if len(chosen) > len(va):
                    deficit = max(0, validation_target(len(kept) + len(chosen)) - len(chosen))
                    shared.append(((deficit, -len(categories(chosen)), -len(va), tie(seed, (group,k))),
                                   kept, chosen))
    options = whole or shared
    if options:
        _, tr, va = min(options, key=lambda entry: entry[0])
        return "windows", tr, va
    if all(all_training.values()):
        return "windows", [w for k in keys for w in all_training[k]], []
    # A thin annotation can disappear on the fitted grid. The consumer fits
    # the final scale to the sources named by the returned anchors. Use that
    # exact geometry here too, or the stored coordinates refer to another grid.
    for count in range(len(keys) - 1, 0, -1):
        usable = []
        for contributors in itertools.combinations(keys, count):
            items, _ = collect(contributors, ())
            if all(items[k] for k in contributors):
                anchors = [w for k in contributors for w in items[k]]
                usable.append(((-len(categories(anchors)), -len(anchors), tie(seed,contributors)), anchors))
        if usable:
            return "windows", min(usable, key=lambda candidate: candidate[0])[1], []
    return "windows", [], []
