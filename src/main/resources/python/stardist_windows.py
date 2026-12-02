"""Fit StarDist scale on training sources and expose region-readable model-space views."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import map_coordinates
from jdll_roi import indexed, open_index, annotation_source
from annotation_windows import MaskGrid, allocate
from stardist_data import RegionArray


class ScaledView:
    def __init__(self, source, grid, origin, shape, *, mask, planned=False, held=()):
        self.source,self.grid,self.origin = source,grid,np.asarray(origin)
        self.spatial,self.mask,self.planned,self.held = tuple(shape),mask,planned,held
        self.shape = self.spatial + (() if mask else (source.store.channels,))
        self.ndim,self.size = len(self.shape),math.prod(self.shape)
        self.dtype = np.dtype(np.int32 if mask else np.float32)
        self._analysis = None
        self.needs_validity = planned or any(o<0 or o+n>g for o,n,g in zip(self.origin,self.spatial,grid.shape))

    def coords(self,region):
        axes = [np.arange(s.start or 0,s.stop,s.step or 1) if isinstance(s,slice) else np.array([s]) for s in region]
        return [(a+o+.5)/z for a,o,z in zip(axes,self.origin,self.grid.zoom)]

    def validity(self,region):
        axes = self.coords([slice(*s.indices(n)) for s,n in zip(region,self.spatial)])
        coords = np.ix_(*axes)
        valid = np.ones(tuple(len(a) for a in axes),bool)
        for a,n in zip(coords,self.grid.native):
            valid &= (a>=0)&(a<n)
        for bounds in self.held:
            contact = np.ones_like(valid)
            for a,(lo,hi) in zip(coords,bounds):
                contact &= (a>lo-.5)&(a<hi+.5)
            valid &= ~contact
        return valid

    def read(self,selection):
        spatial = selection[:len(self.spatial)]
        axes = self.coords(spatial)
        low = np.maximum(0,np.floor([a.min()-.5 for a in axes]).astype(int))
        hi = np.minimum(self.grid.native,np.ceil([a.max()-.5 for a in axes]).astype(int)+1)
        if np.any(hi<=low):
            out = np.zeros(tuple(len(a) for a in axes)+self.shape[len(axes):],self.dtype)
        else:
            slices = tuple(slice(a,b) for a,b in zip(low,hi))
            if self.mask:
                tile = np.asarray(self.source.raw(True)[slices])
                ids = [np.clip(np.floor(a).astype(int)-l,0,n-1) for a,l,n in zip(axes,low,tile.shape)]
                out = tile[np.ix_(*ids)]
            else:
                tile = self.source.normalized(slices)
                coords = np.meshgrid(*(a-l-.5 for a,l in zip(axes,low)),indexing="ij")
                out = np.stack([map_coordinates(c,coords,order=1,mode="nearest",prefilter=False)
                                for c in np.moveaxis(tile,-1,0)],axis=-1)
            for d,(a,n) in enumerate(zip(axes,self.grid.native)):
                bad = (a<0)|(a>=n)
                if bad.any():
                    np.swapaxes(out,0,d)[bad] = 0
        squeeze = tuple(i for i,s in enumerate(spatial) if not isinstance(s,slice))
        if not self.mask:
            out = out[...,selection[-1]]
        return np.squeeze(out,axis=squeeze)

    def __getitem__(self,selection):
        return np.asarray(RegionArray(self.shape,self.dtype,self.read)[selection])

    def __array__(self,dtype=None,copy=None):
        return np.asarray(self[...],dtype=dtype)

    @property
    def analysis(self):
        if self._analysis is None:
            measurement = self.source.analysis
            points = measurement["foreground"]
            if len(points):
                pos = (np.array(np.unravel_index(points,self.grid.native)).T+.5)*self.grid.zoom
                pos = np.floor(pos).astype(int)-self.origin
                pos = pos[np.all((pos>=0)&(pos<self.spatial),axis=1)]
                points = np.ravel_multi_index(pos.T,self.spatial)
            objects = {}
            for key,box in self.grid.boxes.items():
                lo,hi = np.asarray(box).T-self.origin
                lo,hi = np.maximum(0,lo),np.minimum(self.spatial,hi)
                if np.all(hi>lo):
                    count = measurement["objects"][key][0]
                    objects[key] = (max(1,round(count*np.prod(self.grid.zoom))),lo,hi)
            self._analysis = dict(objects=objects,foreground=points)
        return self._analysis


def prepare(train, val, config, parent, measure, configure_anisotropy, run, automatic, notify,check):
    """Return original train/val source roles, fitted scale, and transformed views."""
    from jdll_training_continuation import read_json,source_name,validation_signature
    root = Path(run.source_root)
    def key_for(source):
        bounds = getattr(source,"bounds",None)
        path = source_name(source.image,root)
        return path if bounds is None else f"{path}#{tuple(map(tuple,bounds))}"
    labels = {key_for(a.source):a for a in train+val}
    sources = {k:a.source for k,a in labels.items()}
    patch = tuple(config["train_patch_size"])
    dim = len(patch)
    original_config = {k:config.get(k) for k in ("anisotropy","rays_json","grid")}
    fits = {}
    parent_data = read_json(Path(parent)/"model_metadata.json") if parent and Path(parent).is_dir() else {}
    parent_scale = (parent_data or {}).get("instance_scale",{})
    sizes = {}
    objects = {k:{i:SimpleNamespace(bounds=tuple(zip(lo,hi))) for i,(_,lo,hi) in s.analysis["objects"].items()}
               for k,s in sources.items()}
    ordered = sorted(sources)

    def geometry(keys):
        keys = tuple(sorted(keys))
        if keys in fits:
            return fits[keys]
        for k,v in original_config.items():
            if v is not None:
                config[k]=v
            else:
                config.pop(k,None)
        configure_anisotropy([(sources[k].image,sources[k].mask) for k in keys],[labels[k] for k in keys])
        spacing = np.asarray(config.get("anisotropy",(1,)*dim)) if dim==3 else np.ones(2)
        for i,k in enumerate(ordered):
            sig = (k,tuple(spacing))
            if sig not in sizes:
                check()
                measured = measure(labels[k],i)
                sizes[sig] = measured["diameter"] if measured else None
        d = {k:sizes[k,tuple(spacing)] for k in ordered}
        known = [d[k] for k in keys if d[k] is not None]
        if not known:
            fits[keys] = None
            return None
        raw = float(np.median(known))
        target = (.25 if dim==2 else .625)*min(min(np.asarray(patch)*spacing),min(patch)*min(spacing))
        measure_name = "equivalent_circle_diameter" if dim == 2 else "equivalent_sphere_diameter"
        unit = "pixels" if dim == 2 else "minimum_voxel_spacing_pixels"
        parent_p50 = parent_scale.get("model_space_p50")
        if (parent_scale.get("dimensions") == dim and parent_scale.get("measure") == measure_name
                and parent_scale.get("size_unit") == unit and isinstance(parent_p50,(float,int))
                and np.isfinite(parent_p50) and parent_p50 > 0):
            target = min(target,parent_p50)
        scale = np.clip(target/raw,.25,1.)
        reference = dict(raw_p50=raw,model_space_p50=raw*scale,model_space_p90=float(np.percentile(known,90)*scale),
                         nominal_scale=scale,target_object_size=target)
        grids = {}
        for k,s in sources.items():
            table = open_index(s.mask) if indexed(s.mask) else None
            factors = (scale,np.clip(reference["model_space_p50"]/d[k],.25,1.) if d[k] else 1.)
            grids[k] = tuple([MaskGrid(k,s.shape,patch,f,objects[k],array=labels[k],index=table)] for f in factors)
        fits[keys] = grids, reference, {k:config.get(k) for k in original_config}
        return fits[keys]

    annotated = [k for k in ordered if objects[k]]
    planned = False
    automatic = automatic and 1<=len(annotated)<=5
    if automatic:
        notify("Finding a suitable training and validation split.")
        def candidate(keys):
            fit = geometry(keys)
            if fit is None:
                return {k:([],[]) for k in ordered}
            return fit[0]
        route,tr,va = allocate(annotated,candidate,small=len(annotated)==len(ordered),check=check,run=run,
                               source_paths={k:(s.image,s.mask) for k,s in sources.items()})
        planned = route=="windows"
        training = sorted({a.source for a in tr}) if planned else tr
        validation = sorted({a.source for a in va}) if planned else va
    else:
        training = [key_for(x.source) for x in train]
        validation = [key_for(x.source) for x in val if x.source.analysis["objects"] or not indexed(x.source.mask)]
    fitted = geometry(training) if training else None
    if fitted is None:
        raise ValueError("No eligible StarDist training instance diameter could be measured. Check masks and border objects.")
    grids,reference,selected_config = fitted
    from jdll_roi.calibration import calibration_summary, measured_spacing
    reference = dict(reference)
    reference["calibration"] = calibration_summary(
        {k:measured_spacing(sources[k].image) for k in training},
        {k:np.full(3,reference["nominal_scale"]) for k in training})
    if dim == 3:
        xy = []
        for k in training:
            boxes = [(hi[-1]-lo[-1])*(hi[-2]-lo[-2])
                     for n,lo,hi in sources[k].analysis["objects"].values()
                     if n>=4 and np.all(lo>0) and np.all(hi<sources[k].shape)]
            if boxes:
                if len(boxes)>21:
                    import random
                    boxes = random.Random(5489+ordered.index(k)).sample(boxes,21)
                xy.append(float(np.median(2*np.sqrt(np.asarray(boxes)/np.pi))))
        if xy:
            reference["model_space_xy_p50"] = float(np.median(xy)*reference["nominal_scale"])

    config.update({k:v for k,v in selected_config.items() if v is not None})
    held = {}
    if planned:
        for a in va:
            held.setdefault(a.source,[]).append(a.native_bounds)
    def views(keys,anchors,role):
        import itertools
        xs,ys = [],[]
        for k,anchor in ((a.source,a) for a in anchors) if planned else ((k,None) for k in keys):
            grid = grids[k][role][0]
            shape = patch if planned else tuple(max(p,n) for p,n in zip(patch,grid.shape))
            origin = anchor.origin if planned else tuple(-((p-n)//2) for p,n in zip(shape,grid.shape))
            fixed_tiles = automatic and route=="whole_small" and role==1
            origins = itertools.product(*(range(0,n,p) for n,p in zip(grid.shape,patch))) if fixed_tiles else (origin,)
            for o in origins:
                for group,mask in ((xs,False),(ys,True)):
                    view = ScaledView(sources[k],grid,o,patch if fixed_tiles else shape,mask=mask,planned=planned or fixed_tiles,
                                      held=held.get(k,()) if role==0 else ())
                    view.whole_small = automatic and route=="whole_small"
                    group.append(view)
        return xs,ys
    if automatic:
        from collections import Counter
        storage = sources[training[0]].store
        if hasattr(storage, "plan_reads"):
            reads = Counter(a.source for a in tr+va) if planned else Counter(training+validation)
            storage.plan_reads({sources[k]:n for k,n in reads.items()})
        def identity(k):
            return [source_name(f,root) for f in (sources[k].image,annotation_source(sources[k].mask))]
        fields = [(sources[a.source].image,sources[a.source].mask,a.native_bounds) for a in va] if planned else [
            (sources[k].image,sources[k].mask,()) for k in validation]
        split = dict(train=[identity(k) for k in training],val=[identity(k) for k in validation],
                     route=route,patch=list(patch),seed=42,planner_version=1,scale=reference,
                     sources={identity(k)[0]:dict(shape=list(s.shape),axes="ZYX"[-dim:]) for k,s in sources.items()},
                     windows={r:[dict(a.record(),source=identity(a.source)[0]) for a in group]
                              for r,group in (("train",tr),("val",va))} if planned else {})
        run.write_split(split)
        run.info["validation"] = validation_signature(root,fields)
        run.flush()
    return (*views(training,tr if planned else (),0),*views(validation,va if planned else (),1),
            [labels[k] for k in training],reference,planned)
