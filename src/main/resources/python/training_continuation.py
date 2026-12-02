"""On-disk contract shared by the DeepIcy training workers and model picker."""
import hashlib
import json
import os
import shutil
from pathlib import Path
from functools import lru_cache
from dataclasses import replace


def indexed_holdout(index, region, minimum, fraction=0.2):
    """Choose a seam between whole objects without materializing a plane or volume."""
    import numpy as np

    analysis = index.statistics(region)
    bounds = tuple(region) or tuple((0, n) for n in index.shape)
    for axis in sorted(range(len(bounds)), key=lambda i: -analysis.shape[i] / minimum[i]):
        n = analysis.shape[axis]
        difference = np.zeros(n + 1, dtype=np.int64)
        start, end = n, 0
        for obj in analysis.objects.values():
            lo, hi = obj.bounds[axis]
            start, end = min(start, hi), max(end, lo)
            difference[lo + 1] += 1
            difference[hi] -= 1
        lo, hi = max(minimum[axis], start), min(n - minimum[axis], end)
        if lo > hi:
            continue
        choices = np.flatnonzero(np.cumsum(difference)[lo : hi + 1] == 0) + lo
        if len(choices):
            cut = bounds[axis][0] + int(choices[np.argmin(np.abs(choices - n * (1 - fraction)))])
            left, right = list(bounds), list(bounds)
            left[axis], right[axis] = (bounds[axis][0], cut), (cut, bounds[axis][1])
            return tuple(left), tuple(right)
    raise ValueError(f"No disjoint spatial holdout containing complete objects in {index.source}")


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def source_pairs(root):
    return read_json(Path(root) / "jdll-source-pairs.json")


def source_name(path, root):
    """Keep splits portable within a dataset and support external Windows volumes."""
    try:
        return Path(os.path.relpath(path, root)).as_posix()
    except ValueError:
        return Path(path).absolute().as_posix()


def image_cache_mb(masks, setting="auto"):
    """Share the coordinator's RAM snapshot with every reader using its annotation job."""
    if setting == "auto":
        for mask in masks:
            path = Path(mask)
            if path.suffix.lower() not in {".jroi", ".jref"}:
                continue
            budget = path.parent / "image-cache-bytes"
            if budget.is_file():
                return int(budget.read_text()) / 1024**2
    return setting


def paired_cache_mb(sources, setting="auto"):
    return image_cache_mb((m for role in ("train","val") for _,m in (sources or {}).get(role,())), setting)


def lock_worker(stream):
    stream.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.lockf(stream, fcntl.LOCK_EX | fcntl.LOCK_NB, 1)


def active_worker(folder):
    path = folder / ".training.lock"
    if not path.exists():
        return False
    try:
        with path.open("r+b") as stream:
            lock_worker(stream)
    except OSError:
        return True
    return False


def select_checkpoint(directory, info):
    slots = info.get("checkpoints", {})
    for field in ("state", "weights"):
        for kind in ("best", "last"):
            slot = slots.get(kind, {})
            if not slot.get("weights") or not (directory / slot["weights"]).is_file():
                continue
            snapshot = slot.get("snapshot")
            if snapshot and not (directory / snapshot).is_file():
                if field == "state":
                    continue
                snapshot = None
            if slot.get(field) and (directory / slot[field]).is_file():
                if field == "state" and slot.get("state_bytes") is not None and (directory / slot[field]).stat().st_size != slot["state_bytes"]:
                    continue
                if field == "state" and any(not (directory / name).is_file() for name in slot.get("companions", [])):
                    continue
                return dict(slot, weights=snapshot or slot["weights"], kind=kind, restore=field == "state")
    return None


class TrainingRun:
    def __init__(self, directory, epochs, base=None, legacy=None, *, report=None):
        self.report = report
        self.directory = Path(directory).absolute()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "continuation.json"
        if self.path.exists():
            raise FileExistsError(f"Training directory already contains a run: {self.directory}")
        self.parent = None
        self.selected = None
        self.previous = {}
        if base and Path(base).exists():
            base = Path(base).absolute()
            candidates = [base] if base.is_dir() else [base.parent, base.parent.parent]
            if self.directory == candidates[0] or (candidates[0].name in {"weights", "checkpoints", "training-state"}
                                                  and self.directory == candidates[0].parent):
                raise ValueError("Select a new output directory for training from this model")
            for folder in candidates:
                previous = read_json(folder / "continuation.json")
                if not previous and legacy and Path(legacy["directory"]) == folder:
                    previous = legacy
                if previous and previous["status"] != "complete" and not active_worker(folder):
                    slot = select_checkpoint(folder, previous)
                    if slot:
                        if folder == self.directory:
                            raise ValueError("A continuation requires a new output directory")
                        self.parent, self.previous, self.selected = folder, previous, slot
                    break
        self.start = int(self.selected["epoch"]) if self.selected else 0
        self.total = self.start + epochs
        self.worker = (self.directory / ".training.lock").open("a+b")
        lock_worker(self.worker)
        if self.path.exists():
            self.worker.close()
            raise FileExistsError(f"Training directory already contains a run: {self.directory}")
        self.info = dict(version=1, status="running", epochs=self.total, checkpoints={})
        if self.selected:
            self.info["parent"] = str(self.parent)
        self.flush()

    def flush(self):
        atomic_json(self.path, self.info)

    @property
    def validation_changed(self):
        return not self.info.get("validation") or self.info["validation"] != self.previous.get("validation")

    def use_fine_tuning(self):
        self.total -= self.start
        self.start = 0
        self.selected = None
        self.info.update(epochs=self.total)
        self.flush()

    def finish(self, status):
        self.info["status"] = status
        self.flush()
        if status != "running":
            self.worker.close()

    def checkpoint(self, kind, epoch, weights, state=None, score=None):
        weights = Path(weights).absolute()
        slot = dict(epoch=int(epoch), weights=weights.relative_to(self.directory).as_posix())
        if state is not None:
            state = Path(state).absolute()
            if state == weights:
                # Native U-Net and Lightning replace the public filenames each epoch.
                # Keep the previous generation valid until its index has been replaced.
                generation = state.with_name(f"continuation-epoch-{epoch}{state.suffix}")
                if not generation.exists():
                    try:
                        os.link(state, generation)
                    except OSError:
                        tmp = generation.with_suffix(".tmp")
                        shutil.copyfile(state, tmp)
                        os.replace(tmp, generation)
                state = generation
            else:
                # The public best/last filenames can advance before a new index is committed.
                # Tie the optimizer to native weights from exactly this epoch.
                snapshot = self.directory / ".continuation" / f"weights-{epoch}{weights.suffix}"
                snapshot.parent.mkdir(exist_ok=True)
                if not snapshot.exists():
                    # Keras can overwrite its public best HDF5 file in place.
                    if not (weights.suffix == ".h5" and kind == "best"):
                        try:
                            os.link(weights, snapshot)
                        except OSError:
                            pass
                    if not snapshot.exists():
                        temporary = snapshot.with_suffix(".tmp")
                        shutil.copyfile(weights, temporary)
                        os.replace(temporary, snapshot)
                slot["snapshot"] = snapshot.relative_to(self.directory).as_posix()
            slot["state"] = state.relative_to(self.directory).as_posix()
            slot["state_bytes"] = state.stat().st_size
            if state.suffix == ".index":
                slot["companions"] = [p.relative_to(self.directory).as_posix()
                                      for p in state.parent.glob(state.stem + ".data-*")]
                schedule = state.with_suffix(".json")
                if schedule.is_file():
                    slot["companions"].append(schedule.relative_to(self.directory).as_posix())
        if score is not None:
            slot["score"] = score
        previous = self.info["checkpoints"].get(kind, {})
        old = previous.get("state")
        self.info["checkpoints"][kind] = slot
        self.flush()
        if old and Path(old).name.startswith("continuation-epoch-") and not any(
                s.get("state") == old for s in self.info["checkpoints"].values()):
            (self.directory / old).unlink(missing_ok=True)
        snapshot = previous.get("snapshot")
        if snapshot and not any(s.get("snapshot") == snapshot for s in self.info["checkpoints"].values()):
            (self.directory / snapshot).unlink(missing_ok=True)

    @staticmethod
    def pair_lists(root, pair_type):
        sources = source_pairs(root)
        if sources:
            return [[pair_type(Path(i), Path(m), Path(i).stem) for i,m in sources[group]]
                    for group in ("train","val")]
        return None

    def source_names(self):
        split = read_json(self.directory / "split.json")
        names = {}
        for pair in split.get("train", []) + split.get("val", []):
            image = self.source_root / pair[0]
            if image.is_file():
                stat = image.stat()
                names[stat.st_dev, stat.st_ino] = pair
        return names

    @staticmethod
    def domain_index(pair):
        """StarDist wraps its source; the PyTorch readers carry the mask path directly."""
        path = getattr(getattr(pair, "source", pair), "mask", None)
        if path is not None and Path(path).suffix.lower() in {".jroi", ".jref"}:
            from jdll_roi import open_index
            return open_index(path)
        return None

    @staticmethod
    def domain_mask(pair):
        if hasattr(pair, "source"):
            mask = pair.source.raw(True)
            return mask[tuple(slice(a, b) for a, b in pair.region)] if pair.region else mask
        from jdll_unet.geometry import load_domain_mask
        return load_domain_mask(pair, dimensions=None, raw=True)

    @staticmethod
    def region_pair(pair, bounds):
        if hasattr(pair, "plane_positive_counts"):
            # Native dataset planning uses per-region plane counts and eligible Z centers.
            from jdll_unet.geometry import with_region
            return with_region(pair, tuple(bounds), "spatial_holdout")
        return replace(pair, region=tuple(bounds))

    def split_annotated_domain(self, pair, train, val):
        import numpy as np

        index = self.domain_index(pair)
        if index is not None:
            left, right = indexed_holdout(
                index, pair.region,
                getattr(self, "minimum_region_shape", (2,) * len(index.shape)),
            )
            return ([p for p in train if p is not pair]+[self.region_pair(pair,left)], val+[self.region_pair(pair,right)])
        mask = self.domain_mask(pair)
        for axis in sorted(range(mask.ndim), key=lambda i: -mask.shape[i]):
            view = np.moveaxis(mask, axis, 0)
            minimum = getattr(self, "minimum_region_shape", (2,) * mask.ndim)[axis]
            axes = tuple(range(1, view.ndim))
            cut_objects = np.any((view[:-1] != 0) & (view[:-1] == view[1:]), axis=axes)
            count = np.cumsum(np.count_nonzero(view, axis=axes))
            cuts = [int(i) for i in np.flatnonzero(~cut_objects) + 1
                    if 0 < count[i-1] < count[-1] and min(i, len(view)-i) >= minimum]
            if cuts:
                left = list(pair.region or [(0, n) for n in mask.shape])
                right = left.copy()
                start, end = left[axis]
                cut = start + min(cuts, key=lambda i: abs(i/len(view) - .8))
                left[axis], right[axis] = (start, cut), (cut, end)
                return ([p for p in train if p is not pair] + [self.region_pair(pair, left)],
                        val + [self.region_pair(pair, right)])
        raise ValueError(f"No disjoint holdout with complete annotated objects on both sides of {pair.image}. "
                         "Supply another annotated image.")

    def restore_domains(self, train, val, notify):
        """Recover disjoint regions from a previous automatic single-source holdout."""
        if getattr(self, "spatial_source", None):
            pair = next(p for p in train if os.path.samefile(p.image, self.spatial_source))
            return self.split_annotated_domain(pair, train, val)
        if not self.parent or not (self.directory / "split.json").exists():
            return train, val
        regions = read_json(self.parent / "split.json").get("spatial", [])
        if not regions:
            return train, val
        names = self.source_names()
        result = {"train": [], "val": []}
        seen = set()
        for group, pairs in (("train", train), ("val", val)):
            for pair in pairs:
                stat = Path(pair.image).stat()
                name = names.get((stat.st_dev, stat.st_ino))
                saved = [r for r in regions if r["source"] == name]
                if not saved:
                    result[group].append(pair)
                    continue
                if tuple(name) in seen:
                    continue
                seen.add(tuple(name))
                if any(len(r["region"]) != len(pair.spatial_shape) or any(
                       not 0 <= a < b <= n for (a,b),n in zip(r["region"], pair.spatial_shape)) for r in saved):
                    result["train"].append(pair)
                    notify(f"Source dimensions changed for {name[0]}. Rebuilding its validation holdout.")
                    continue
                for r in saved:
                    result[r["split"]].append(self.region_pair(pair, [tuple(v) for v in r["region"]]))
        train, val = result["train"], result["val"]

        def positive(pair):
            index = self.domain_index(pair)
            if index is not None:
                return bool(index.statistics(pair.region).objects)
            return self.domain_mask(pair).any()

        if val and not any(positive(p) for p in val):
            annotated = (p for p in sorted(train, key=lambda p: bool(p.region)) if positive(p))
            candidate = next(annotated, None)
            if candidate is None:
                raise ValueError("No annotated objects remain in the training or validation sources.")
            notify(f"The previous validation regions contain no objects. Bringing annotations from {Path(candidate.image).name} into validation.")
            if next(annotated, None) is None:
                return self.split_annotated_domain(candidate, train, val)
            train = [p for p in train if p is not candidate]
            val.append(candidate)
        return train, val

    def write_split(self, record):
        if hasattr(self, "window_history"):
            record["planning"],record["windows"] = self.window_history
        atomic_json(self.directory / "split.json", record)
        if self.report is None:
            return
        route = record.get("route")
        ntrain, nval = (len(record[role]) for role in ("train","val"))
        if route == "whole_small":
            self.report(f"Holding out one whole annotated image for validation. Training uses the other {ntrain} images.")
        elif route == "windows":
            train, val = (record["windows"][role] for role in ("train","val"))
            if not val:
                self.report(f"Using all {len(train)} annotated windows from {ntrain} source(s) for training. "
                            "No holdout met the capacity, annotated-window and training-coverage requirements.")
            else:
                shared = {w["source"] for w in train} & {w["source"] for w in val}
                holdout = "Validation shares a source with training." if shared else "Validation holds out entire sources."
                self.report(f"Training uses {len(train)} windows from {ntrain} source(s). "
                            f"Validation uses {len(val)} fixed windows from {nval} source(s). {holdout}")

    def record_windows(self, route, sources, train, val, seed, patch):
        from jdll_roi import annotation_source, indexed

        def names(key):
            p = sources[key]
            annotation = annotation_source(p.mask) if indexed(p.mask) else p.mask
            return [source_name(f, self.source_root) for f in (p.image, annotation)]

        planned = route == "windows"
        result = dict(route=route, planner_version=1, seed=int(seed), patch=list(map(int,patch)),
                      sources={k:dict(shape=list(map(int,p.spatial_shape)), axes=p.mask_axes)
                               for k,p in sources.items()}, windows={})
        fields = []
        for role, items in (("train", train), ("val", val)):
            keys = sorted({a.source for a in items}) if planned else list(items)
            result[role] = [names(k) for k in keys]
            if planned:
                result["windows"][role] = [a.record() for a in items]
            if role == "val":
                fields = ([(sources[a.source].image, sources[a.source].mask, (a.plane,a.native_bounds))
                           for a in items] if planned else [(sources[k].image,sources[k].mask,()) for k in keys])
        self.write_split(result)
        self.info["validation"] = validation_signature(self.source_root, fields)
        self.flush()

    def record_domains(self, train, val):
        if not (self.directory / "split.json").is_file():
            if getattr(self, "spatial_source", None):
                digest = hashlib.sha256(self.info.get("validation", "").encode())
                for image, mask, region in val:
                    if region and os.path.samefile(image, self.spatial_source):
                        digest.update(validation_signature(Path(image).parent, [(image,mask,region)]).encode())
                self.info["validation"] = digest.hexdigest()
                self.flush()
            return
        names = self.source_names()
        result = {"train": [], "val": [], "spatial": []}
        held = []
        for group, pairs in (("train", train), ("val", val)):
            for image, mask, region in pairs:
                stat = Path(image).stat()
                name = names[stat.st_dev, stat.st_ino]
                if name not in result[group]:
                    result[group].append(name)
                if region:
                    result["spatial"].append(dict(source=name, region=region, split=group))
                if group == "val":
                    held.append((self.source_root / name[0], self.source_root / name[1], region))
        atomic_json(self.directory / "split.json", result)
        self.info["validation"] = validation_signature(self.source_root, held)
        self.flush()


@lru_cache(maxsize=256)
def source_digest(path, size, modified, changed):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def original_digest(path):
    path = Path(path).resolve()
    stamp = path.stat()
    return source_digest(path, stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns)


def validation_signature(root, fields):
    """Fingerprint original validation pixels/annotations once, including spatial holdouts."""
    root = Path(root).absolute()
    digest = hashlib.sha256()
    files = {}
    for image, annotation, region in sorted(fields, key=lambda f: tuple(str(v) for v in f)):
        for name in (image, annotation):
            path = Path(name).absolute()
            if path.suffix.lower() in {".jroi", ".jref"}:
                from jdll_roi import annotation_source

                path = annotation_source(path)
            if path not in files:
                files[path] = original_digest(path)
            digest.update(json.dumps([source_name(path, root), files[path]]).encode())
        digest.update(json.dumps(region).encode())
    return digest.hexdigest()


def train_dense(trainer, config, **options):
    config = dict(config)
    if config.get("data_cache_mb", "auto") == "auto":
        config["data_cache_mb"] = paired_cache_mb(source_pairs(config["dataset_path"]))
    from jdll_unet.callbacks import CallbackDispatcher
    status = CallbackDispatcher(options.get("task", options.get("callback")))
    run = TrainingRun(config.get("model_dir") or config["output_dir"], int(config["epochs"]),
                      config.get("base_model"), config.pop("_jdll_legacy", None),
                      report=lambda message: status.emit("message", message=message))
    import sys
    run.window_planner = sys.modules.get("annotation_windows")
    run.source_root = Path(config.pop("_jdll_source_root", config["dataset_path"])).absolute()
    run.spatial_source = config.pop("_jdll_spatial_source", None)
    run.info["dataset"] = str(run.source_root)
    signature = run.directory / "validation.sha256"
    if signature.is_file():
        run.info["validation"] = signature.read_text()
    run.flush()
    try:
        result = trainer(dict(config, _jdll_run=run), **options)
    except BaseException as error:
        run.finish("cancelled" if "cancel" in type(error).__name__.lower() else "failed")
        raise
    finally:
        import sys
        if "jdll_roi" in sys.modules:
            sys.modules["jdll_roi"].open_index.cache_clear()
            # A cancelled trainer can leave loader/callback cycles alive until
            # the next collection. Release their file mappings before Java
            # reclaims this job's indices on Windows.
            import gc
            gc.collect()
    run.finish("cancelled" if result.get("cancelled") else "complete")
    return result
