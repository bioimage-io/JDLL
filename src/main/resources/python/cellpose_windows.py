"""Cellpose CPnet batches from original image coordinates and full-object flows."""

import math
import itertools
from dataclasses import replace
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from cellpose import dynamics
from jdll_roi import annotation_source, indexed, open_index
from jdll_unet.crop_reading import CropArray
from jdll_unet.label_statistics import analyze_mask
from skimage.measure import label
from annotation_windows import Anchor, MaskGrid, allocate
from jdll_training_continuation import source_name


class Plane:
    def __init__(self, pair, z, reader, work, number, channels, root):
        self.pair, self.z, self.channels = pair, z, channels
        self.key = source_name(pair.image,root)
        self.image = CropArray(pair, reader, center_z=z, statistics={"type": "none"})
        self.mask = CropArray(pair, reader, center_z=z, mask=True)
        self.shape = self.mask.shape
        self.index = open_index(pair.mask) if indexed(pair.mask) else None
        if self.index:
            stats = self.index.statistics(((z, z+1), (0,self.shape[0]), (0,self.shape[1]))) if z is not None else self.index.statistics()
            self.objects = stats.planes[0]
        else:
            raw = self.mask[...]
            components, count = label(raw, connectivity=1, background=0, return_num=True)
            if count > np.count_nonzero(np.unique(raw)):
                # This source requires the same component repair as ordinary Cellpose
                # training. Keep this one native backing only when the IDs change.
                output = work / f"components-{number}.npy"
                if shutil.disk_usage(work).free < components.size * 4 + 4096:
                    raise OSError(28, f"Insufficient disk space for repaired labels of {pair.image}")
                np.save(output, components.astype(np.int32))
                self.mask = np.load(output, mmap_mode="r")
                raw = self.mask
            self.objects = analyze_mask(raw, pair.mask).objects
        self.object_ids = np.array(sorted(self.objects), dtype=np.int64)
        self.bounds = np.array([self.objects[i].bounds for i in self.object_ids], dtype=int).reshape(-1, 2, 2)
        self.flow_offsets = {}
        self.flow_storage = None
        self.normalization = None

    def close(self):
        for value in (self.mask, self.flow_storage):
            if isinstance(value, np.memmap):
                value._mmap.close()
        self.flow_storage = None

    def grid(self, diameter, reference, size):
        return MaskGrid(self.key, self.shape, (size, size), reference / diameter, self.objects,
                        array=self.mask, index=self.index, plane=self.z)

    def intersect(self, lo, hi):
        return self.object_ids[np.all((self.bounds[:, :, 0] < hi) & (self.bounds[:, :, 1] > lo), axis=1)]

    def image_region(self, slices):
        from jdll_cellpose_data import pack_channels
        return pack_channels(self.image[(slice(None), *slices)], self.channels)

    def flow_objects(self, anchors):
        wanted = set()
        for a in anchors:
            box = np.array(a.native_bounds)
            center = box.mean(axis=1)
            # Native rescale=True gives jitter .75..1.25, rotation through 360°
            # and translation up to half of the excess scaled core. Include
            # interpolation support on both sides.
            radius = np.linalg.norm(np.diff(box, axis=1)) * (.5 + .125) / .75 + 2
            wanted.update(self.intersect(center - radius, center + radius))
        return wanted

    def prepare(self, anchors, wanted, work, index, check):
        samples = []
        for i,a in enumerate(anchors):
            check()
            if i % max(1, math.ceil(len(anchors)/32)) == 0:
                center = np.array(a.native_bounds).mean(axis=1)
                c = np.clip(np.floor(center).astype(int), 0, np.array(self.shape)-1)
                tile = self.image_region(tuple(slice(max(0,v-32), min(n,v+32)) for v,n in zip(c,self.shape)))
                samples.append(tile.reshape(2,-1))
        values = np.percentile(np.concatenate(samples, axis=1), [1,99], axis=1)
        self.normalization = values.astype(np.float32)
        if not wanted:
            return
        path = work / f"object-flows-{index}.bin"
        size = sum(8 * math.prod(b-a for a,b in self.objects[i].bounds) for i in wanted)
        if shutil.disk_usage(work).free < size + 4096:
            raise OSError(28, f"Cellpose requires {size} bytes for the complete objects in {self.pair.image}")
        with path.open("wb") as stream:
            for obj in sorted(wanted):
                check()
                selection = tuple(slice(a,b) for a,b in self.objects[obj].bounds)
                mask = np.asarray(self.mask[selection]) == obj
                flow = dynamics.masks_to_flows(mask.astype(np.int32), device=torch.device("cpu")).astype(np.float32)
                self.flow_offsets[obj] = stream.tell() // 4
                flow.tofile(stream)
        self.flow_storage = np.memmap(path, dtype=np.float32, mode="r")

    def targets(self, lo, hi):
        slices = tuple(slice(a,b) for a,b in zip(lo,hi))
        labels = np.asarray(self.mask[slices])
        flow = np.zeros((2, *(hi-lo)), np.float32)
        for obj in self.intersect(lo,hi):
            if obj not in self.flow_offsets:
                continue
            bounds = np.array(self.objects[obj].bounds)
            size = bounds[:,1] - bounds[:,0]
            start = self.flow_offsets[obj]
            vector = self.flow_storage[start:start+2*math.prod(size)].reshape(2,*size)
            low, high = np.maximum(bounds[:,0],lo), np.minimum(bounds[:,1],hi)
            src = tuple(slice(a,b) for a,b in zip(low-bounds[:,0],high-bounds[:,0]))
            dst = tuple(slice(a,b) for a,b in zip(low-lo,high-lo))
            view = flow[(slice(None),*dst)]
            foreground = labels[dst] == obj
            view[:,foreground] = vector[(slice(None),*src)][:,foreground]
        return labels, flow


class PreparedBatches:
    def __init__(self, pairs, reader, work, root, channels, reference, patch, check, notify, split_writer, check_space=None, cleanup=None,
                 *, small=True, run=None):
        self.planes, self.diameters = {}, {}
        keys = {}
        for pair in pairs:
            check()
            key = source_name(pair.image,root)
            sizes = []
            planes = range(pair.domain_shape[0]) if len(pair.domain_shape) == 3 else (None,)
            for z in planes:
                if not pair.plane_positive_counts[z or 0]:
                    continue
                plane = Plane(pair,z,reader,work,len(self.planes),channels,root)
                if cleanup is not None:
                    cleanup.callback(plane.close)
                sizes.extend(math.sqrt(r.count) for r in plane.objects.values())
                keys.setdefault(key, []).append(plane)
                self.planes[key,z] = plane
            if sizes:
                self.diameters[key] = max(5., 2 * np.median(sizes) / np.sqrt(np.pi))
        self.reference, self.check = reference, check
        grids = {key: [plane.grid(self.diameters[key],reference,patch) for plane in pp] for key,pp in keys.items()}
        route, tr, va = allocate(keys, lambda training: {k:(v,v) for k,v in grids.items()}, check=check,small=small,
                run=run,source_paths={source_name(p.image,root):(p.image,p.mask) for p in pairs})
        self.route = route
        self.train_sources = list(tr) if route == "whole_small" else sorted({a.source for a in tr})
        self.val_sources = list(va) if route == "whole_small" else sorted({a.source for a in va})
        self.planned = route == "windows"
        from collections import Counter
        reads = (Counter(root/a.source for a in tr+va) if self.planned else
                 {p.image:max(1,math.ceil(math.prod(p.domain_shape)/patch**2)) for p in pairs})
        reader.plan_sources(reads,work)
        by_plane = {(key,g.plane):g for key,group in grids.items() for g in group}
        self.grids = by_plane
        if not self.planned:
            def tiles(keys, validation):
                group = []
                for key in keys:
                    for grid in grids[key]:
                        for origin in itertools.product(*(range(0,n,p) for n,p in zip(grid.shape,grid.patch))):
                            if validation or grid.counts(origin):
                                group.append(Anchor(key,grid.plane,origin,grid.patch,grid.shape,
                                                    grid.outline(origin),frozenset()))
                return group
            tr, va = tiles(tr,False),tiles(va,True)
        if not tr:
            raise ValueError("No Cellpose windows contain trainable cells at the training scale")
        self.groups = {"train":tr,"val":va}
        self.counts = {(a.source,a.plane,a.origin):len(by_plane[a.source,a.plane].counts(a.origin)) for a in tr+va}
        self.train_count, self.validation_count = len(tr),len(va)
        self.source_diameters = [self.diameters[k] for k in self.train_sources]
        self.holdouts = {}
        for a in va:
            self.holdouts.setdefault((a.source,a.plane),[]).append(a.native_bounds)
        fields = {}
        for a in tr+va:
            fields.setdefault((a.source,a.plane),[]).append(a)
        objects = {key:self.planes[key].flow_objects(anchors) if self.planned else set(self.planes[key].objects)
                   for key,anchors in fields.items()}
        if check_space is not None:
            flow_bytes = sum(8*math.prod(b-a for a,b in self.planes[key].objects[obj].bounds)
                             for key,ids in objects.items() for obj in ids)
            check_space([], [], flow_bytes, min(3,len(va) or len(tr))*patch**2)
        for n,(key,plane) in enumerate(self.planes.items()):
            anchors = fields.get(key)
            if anchors:
                plane.prepare(anchors,objects[key],work,n,check)
        split_writer(self,tr,va)

    def render(self, anchor, role, rng=None, *, size=None, size_fit=False, scale_range=.5, allow_empty=False):
        """One inverse affine map addresses the original image, labels, flows and ownership."""
        self.check()
        key = anchor.source,anchor.plane
        plane = self.planes[key]
        size = size or anchor.patch[0]
        base = np.array(anchor.native_bounds)
        native_extent = base[:,1] - base[:,0]
        for attempt in range(17):
            random = rng is not None and attempt < 16
            flip = random and rng.random() > .5
            theta = rng.uniform(0,2*np.pi) if random else 0.
            jitter = rng.uniform(1-scale_range/2,1+scale_range/2) if random else 1.
            zoom = (np.ones(2) if size_fit else np.asarray(anchor.patch)/native_extent) * jitter
            shift = rng.uniform(-.5,.5,2) * np.maximum(0,native_extent*zoom-size) if random else np.zeros(2)
            cos,sin = np.cos(theta),np.sin(theta)
            yy,xx = np.indices((size,size),dtype=np.float32)
            yy = (yy+.5-size/2-shift[0])/zoom[0]
            xx = (xx+.5-size/2-shift[1])/zoom[1]
            cy,cx = base.mean(axis=1)
            y = (cy-.5 + yy*cos - xx*sin).astype(np.float32)
            x = (cx-.5 + (-1 if flip else 1)*(xx*cos + yy*sin)).astype(np.float32)
            real = (x >= -.5) & (x < plane.shape[1]-.5) & (y >= -.5) & (y < plane.shape[0]-.5)
            if size_fit and attempt == 16:
                # The native style regressor can request a much wider view. Pad
                # the training-side anchor if all wider transforms hit validation.
                real &= (y+.5>=base[0,0]) & (y+.5<base[0,1]) & (x+.5>=base[1,0]) & (x+.5<base[1,1])
            held = np.zeros_like(real)
            if role == "train":
                for (y0,y1),(x0,x1) in self.holdouts.get(key,()):
                    # Interpolation can read the immediate neighbor of the nearest label.
                    held |= (x > x0-1) & (x < x1) & (y > y0-1) & (y < y1)
            valid = real & ~held
            if not np.any(valid) or 10*np.count_nonzero(real & held) > np.count_nonzero(real):
                continue
            lo = np.maximum(0,np.floor([y.min(),x.min()]).astype(int))
            hi = np.minimum(plane.shape,np.ceil([y.max(),x.max()]).astype(int)+1)
            slices = tuple(slice(a,b) for a,b in zip(lo,hi))
            packed = plane.image_region(slices)
            low,high = plane.normalization
            for c in range(2):
                packed[c] = (packed[c]-low[c])/(high[c]-low[c]) if high[c]-low[c]>1e-3 else 0
            map_x,map_y = x-lo[1],y-lo[0]
            map_x,map_y = map_x.astype(np.float32),map_y.astype(np.float32)
            def sample(a,flag):
                return cv2.remap(a,map_x,map_y,flag,borderMode=cv2.BORDER_CONSTANT)
            image = np.stack([sample(c,cv2.INTER_LINEAR) for c in packed])
            if size_fit:
                image[:,~valid] = 0
                return image,jitter
            labels,flow = plane.targets(lo,hi)
            # Integer lookup preserves arbitrary native instance IDs exactly.
            iy = np.clip(np.floor(map_y+.5).astype(int),0,labels.shape[0]-1)
            ix = np.clip(np.floor(map_x+.5).astype(int),0,labels.shape[1]-1)
            ids = np.where(real,labels[iy,ix],0)
            if not np.any(ids[valid]) and not allow_empty:
                continue
            fy,fx = (sample(f,cv2.INTER_LINEAR) for f in flow)
            if flip:
                fx *= -1
            return image,np.stack([ids>0,fy*cos+fx*sin,fx*cos-fy*sin]).astype(np.float32),valid,ids
        raise ValueError(f"No supervised Cellpose draw at {key}, origin {anchor.origin}")

    def batch(self, role, indices, epoch):
        batch = []
        for i in indices:
            rng = np.random.default_rng([42,epoch,int(i)]) if role=="train" else None
            anchor = self.groups[role][i]
            free = role=="train" and (int(i)+epoch)%20==19
            if free and not self.planned:
                grid = self.grids[anchor.source,anchor.plane]
                origin = tuple(int(rng.integers(min(0,n-p),max(0,n-p)+1)) for n,p in zip(grid.shape,grid.patch))
                anchor = replace(anchor,origin=origin,native_bounds=grid.outline(origin))
            batch.append(self.render(anchor,role,rng,allow_empty=free or role=="val" and not self.planned))
        return tuple(np.stack(items) for items in zip(*[row[:3] for row in batch]))

    def size_batch(self, indices, epoch, size, scale_range):
        images, diameters, factors = [], [], []
        for i in indices:
            a = self.groups["train"][i]
            image,factor = self.render(a,"train",np.random.default_rng([318,epoch,int(i)]),
                                       size=size,size_fit=True,scale_range=scale_range)
            images.append(image)
            diameters.append(self.diameters[a.source])
            factors.append(factor)
        return np.stack(images),np.asarray(diameters),np.asarray(factors)
