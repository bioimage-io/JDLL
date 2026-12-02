"""YOLO views defined in original source pixels. The image is read after drawing its transform."""

import itertools
import math
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.data.augment import RandomHSV
from ultralytics.data.dataset import YOLODataset

from annotation_windows import allocate


class BoxGrid:
    plane = None
    lookup = None

    def __init__(self, source, side):
        self.native = tuple(source["shape"])
        self.patch = side, side
        self.rows = np.asarray(source["boxes"], np.float64).reshape(-1,5)
        sizes = self.rows[:,3:] - self.rows[:,1:3]
        self.scale = min(1., .15 * side / np.median(sizes.min(1))) if len(sizes) else 1.
        self.shape = tuple(max(1, round(n*self.scale)) for n in self.native)
        self.zoom = np.array(self.shape) / self.native
        low = self.rows[:,[2,1]] * self.zoom
        high = self.rows[:,[4,3]] * self.zoom
        self.boxes = {i: tuple(zip(np.floor(lo).astype(int),np.ceil(hi).astype(int))) for i,(lo,hi) in enumerate(zip(low,high))}
        self.low, self.high = low, high

    def outline(self, origin):
        return tuple(zip(origin / self.zoom,(np.asarray(origin)+self.patch) / self.zoom))

    def content(self, origin):
        lo = np.maximum(self.low,origin)
        hi = np.minimum(self.high,np.add(origin,self.patch))
        widths = hi-lo
        # A tiny box earns a native close-up when an overview could supervise it
        # at the closer scale. A sliver of an otherwise large box does not.
        whole = np.all(self.low >= origin,1) & np.all(self.high <= np.add(origin,self.patch),1)
        shorter = (self.rows[:,3:]-self.rows[:,1:3]).min(1)
        zoomed = 12 * widths / self.zoom / shorter[:,None]
        viable = np.all(widths >= 4,1) | (np.any(self.high-self.low < 8,1) & np.all(zoomed >= 4,1))
        return (1,), int(whole.sum()), int(viable.sum())

    def small_source_evidence(self):
        complete = np.all(self.low >= 0,axis=1) & np.all(self.high <= self.shape,axis=1)
        return set(self.rows[complete,0].astype(int)), int(complete.sum())


@dataclass(frozen=True)
class View:
    source: str
    bounds: tuple  # XYXY, native pixel edges
    close: bool = False


def closeups(view, grid, side):
    rows = grid.rows[:,1:]
    low, high = rows[:,:2],rows[:,2:]
    centers = (low+high)*.5
    bounds = np.asarray(view.bounds)
    zoom = side / (bounds[2:] - bounds[:2])
    sizes = ((high-low)*zoom).min(1)
    clipped_low = np.maximum(low,bounds[:2])
    clipped_high = np.minimum(high,bounds[2:])
    shorter = (high-low).min(1)
    kept = (sizes < 8) & np.all(12*(clipped_high-clipped_low)/shorter[:,None]>=4,axis=1)
    for i in np.argsort(sizes,kind="stable"):
        if not kept[i]:
            continue
        native_side = (high[i]-low[i]).min()*side/12.
        midpoint = centers[i]
        if np.any(midpoint < bounds[:2]) or np.any(midpoint >= bounds[2:]):
            midpoint = (clipped_low[i]+clipped_high[i])/2
        lo,hi = midpoint-native_side/2,midpoint+native_side/2
        # Suppress a redundant view only when the neighboring box actually fits.
        kept &= ~(np.all(low>=lo,1) & np.all(high<=hi,1) & ((high-low).min(1)*side/native_side >= 8))
        yield View(view.source,tuple(np.r_[lo,hi]),True)


class Plan:
    def __init__(self, sources, side, check, run=None):
        self.sources, self.side = sources, side
        assigned = all(v.get("role") in ("train","val") for v in sources.values())
        self.grids = {k:BoxGrid(v,side) for k,v in sources.items()
                      if v["boxes"] or assigned and (v["role"]=="train" or v.get("reviewed_negative",False))}
        if not self.grids:
            raise ValueError("No annotated detection objects in the dataset")
        if assigned:
            route = "provided"
            tr,va = ([k for k in self.grids if sources[k]["role"]==r] for r in ("train","val"))
        else:
            route,tr,va = allocate(self.grids,lambda _: {k:([g],[g]) for k,g in self.grids.items()},
                                   small=len(self.grids)==len(sources), check=check, run=run,
                                   source_paths={k:(v["image"], v["annotation"]) for k,v in sources.items()})
        self.route = route
        self.views = {}
        self.holdouts = {}
        self.anchors = {}
        for role, assigned in (("train",tr),("val",va)):
            views = []
            if route in ("whole_small","provided"):
                for key in assigned:
                    grid = self.grids[key]
                    ny,nx = grid.shape
                    axes = [sorted({min(o,max(0,n-side)) for o in range(0,n,side)}) for n in (ny,nx)]
                    for y,x in itertools.product(*axes):
                        (y0,y1),(x0,x1) = grid.outline(np.array((y,x)))
                        if route=="provided" or role=="val" or grid.content((y,x))[2]:
                            views.append(View(key,(x0,y0,x1,y1)))
            else:
                for a in assigned:
                    (y0,y1),(x0,x1) = a.native_bounds
                    views.append(View(a.source,(x0,y0,x1,y1)))
            self.anchors[role] = list(views)
            for view in list(views):
                if role=="val":
                    self.holdouts.setdefault(view.source,[]).append(view.bounds)
                views.extend(closeups(view,self.grids[view.source],side))
            def usable(v):
                rows = self.grids[v.source].rows[:,1:]
                bounds = np.array(v.bounds)
                clipped = np.minimum(rows[:,2:],bounds[2:])-np.maximum(rows[:,:2],bounds[:2])
                return np.any(np.all(clipped*side/(bounds[2:]-bounds[:2])>=4,axis=1))
            self.views[role] = [v for v in dict.fromkeys(views)
                                if usable(v) or not v.close and (route=="provided" or route=="whole_small" and role=="val")]
        if not self.views["train"]:
            raise ValueError("No detection windows contain usable boxes")

    def save(self, run):
        from jdll_training_continuation import atomic_json, source_name, validation_signature
        def ids(role):
            return sorted({v.source for v in self.anchors[role]})
        record = {"version":1,"route":self.route,"seed":42,"patch":[self.side,self.side],
                  "sources":{k:{"image":v["image"],"annotation":v["annotation"],"shape":v["shape"],
                               "scale":self.grids[k].scale} for k,v in self.sources.items() if k in self.grids},
                  "windows":{r:[vars(v) for v in vv] for r,vv in self.views.items()}}
        root = Path(run.info["dataset"])
        if root.is_file():
            root = root.parent
        for role in ("train","val"):
            record[role] = [[k, source_name(self.sources[k]["annotation"],root)] for k in ids(role)]
        if self.route=="provided":
            atomic_json(run.directory/"detection_views.json",record)
        else:
            record["views"] = record.pop("windows")
            run.write_split(record)
        run.info["validation"] = validation_signature(root,[(self.sources[v.source]["image"],
                self.sources[v.source]["annotation"],v.bounds) for v in self.views["val"]])
        run.flush()


def transform(hyp, side, mosaic):
    """Same centered translation, shear, perspective and scale ranges as RandomPerspective."""
    size = 2*side if mosaic else side
    center = np.eye(3)
    center[:2,2] = -size/2
    perspective = np.eye(3)
    perspective[2,:2] = [random.uniform(-hyp.perspective,hyp.perspective) for _ in range(2)]
    rotation = np.eye(3)
    rotation[:2] = cv2.getRotationMatrix2D((0,0),random.uniform(-hyp.degrees,hyp.degrees),
                                           random.uniform(1-hyp.scale,1+hyp.scale))
    shear = np.eye(3)
    shear[0,1],shear[1,0] = [math.tan(math.radians(random.uniform(-hyp.shear,hyp.shear))) for _ in range(2)]
    translation = np.eye(3)
    translation[:2,2] = [side*random.uniform(.5-hyp.translate,.5+hyp.translate) for _ in range(2)]
    matrix = translation @ shear @ rotation @ perspective @ center
    for axis,prob in enumerate((hyp.fliplr,hyp.flipud)):
        if random.random() < prob:
            matrix[axis] = side*matrix[2]-matrix[axis]
    return matrix


class DetectionWindows:
    rect = False
    def __init__(self, plan, reader, role, hyp, channels, strides=(8,16,32)):
        self.plan, self.reader, self.role, self.hyp = plan, reader, role, hyp
        self.channels, self.imgsz = channels, plan.side
        self.strides = tuple(int(s) for s in strides)
        self.views = plan.views[role]
        self.mosaic = hyp.mosaic if role=="train" else 0
        self.hsv = RandomHSV(hyp.hsv_h,hyp.hsv_s,hyp.hsv_v)
        self.im_files = [str(Path(plan.sources[v.source]["image"]).with_name(f"jdll-view-{i:05d}.png"))
                         for i,v in enumerate(self.views)]
        self.view_by_file = dict(zip(self.im_files,self.views))
        self.sources = self
        self.epoch = 0
        self.labels = []
        for v in self.views:
            rows = plan.grids[v.source].rows
            low,high = np.array(v.bounds).reshape(2,2)
            lo,hi = np.maximum(low,rows[:,1:3]),np.minimum(high,rows[:,3:])
            visible = np.all((hi-lo)*self.imgsz/(high-low)>=4,axis=1)
            boxes = np.column_stack(((lo+hi-2*low)/(2*(high-low)),(hi-lo)/(high-low)))[visible]
            self.labels.append(dict(cls=rows[visible,:1].astype(np.float32),bboxes=boxes.astype(np.float32),
                                    bbox_format="xywh",normalized=True,segments=[],keypoints=None,
                                    shape=(self.imgsz,self.imgsz),im_file=self.im_files[len(self.labels)]))
        yy,xx = np.indices((self.imgsz,self.imgsz),dtype=np.float32)
        self.xy = np.stack((xx+.5,yy+.5),axis=-1).reshape(-1,1,2)

    def set_epoch(self,epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.views)

    def info(self,path):
        return self.imgsz,self.imgsz,self.channels,np.dtype("uint8"),"YXC","view"

    def entry(self,path):
        return {"source":self.plan.sources[self.view_by_file[path].source]["image"]}

    def pixels(self,path):
        return self.draw(self.im_files.index(path),False)[0]

    def close_mosaic(self,hyp):
        self.mosaic = 0

    @staticmethod
    def collate_fn(batch):
        masks = torch.stack([b.pop("valid_pixels") for b in batch])
        ids = torch.cat([b.pop("source_object_ids") for b in batch])
        result = YOLODataset.collate_fn(batch)
        result["valid_pixels"] = masks
        result["source_object_ids"] = ids
        return result

    def _render(self,v, source_matrix, tile):
        side = self.imgsz
        rev = np.linalg.inv(source_matrix)
        xy = cv2.perspectiveTransform(self.xy,rev).reshape(side,side,2)
        x,y = xy[...,0],xy[...,1]
        height,width = self.plan.grids[v.source].native
        real = tile & (x>=0) & (y>=0) & (x<width) & (y<height)
        if not real.any():
            return None
        def overlaps(box, support=0):
            x0,y0,x1,y1 = box
            if support:
                # At an exact pixel center the adjacent pixel has zero interpolation weight.
                return (x > x0-support) & (y > y0-support) & (x < x1+support) & (y < y1+support)
            return (x >= x0-support) & (y >= y0-support) & (x < x1+support) & (y < y1+support)
        owned = np.zeros_like(real)
        for box in self.plan.holdouts.get(v.source,()):
            owned |= overlaps(box,.5 if self.role=="train" else 0)
        excluded = (owned if self.role=="train" else ~owned) & real
        if self.role=="train" and excluded.sum()*10 > real.sum():
            return False
        valid = real & ~excluded
        low = np.maximum(0,np.floor(xy[real].min(0)-.5).astype(int))
        high = np.minimum([width,height],np.ceil(xy[real].max(0)-.5).astype(int)+1)
        path = self.plan.sources[v.source]["image"]
        image = self.reader.region_pixels(path,low,high,self.channels)
        mx,my = (x-low[0]-.5).astype(np.float32),(y-low[1]-.5).astype(np.float32)
        output = cv2.remap(image,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        if output.ndim==2:
            output = output[...,None]
        rows = self.plan.grids[v.source].rows
        candidates = np.flatnonzero(np.all(rows[:,3:]>low,1) & np.all(rows[:,1:3]<high,1))
        source = self.plan.sources[v.source]
        annotated = source.get("roi_index")
        memberships = None
        dense_labels = None
        if self.role == "train" and annotated and excluded.any():
            from jdll_roi import open_index
            index = open_index(annotated)
            memberships = index.patch_memberships((y - .5, x - .5), real)
        elif self.role == "train" and "mask_ids" in source and excluded.any():
            native = self.reader.mask_region(source["annotation"],low,high)
            ix = np.clip(np.floor(x).astype(int)-low[0],0,native.shape[1]-1)
            iy = np.clip(np.floor(y).astype(int)-low[1],0,native.shape[0]-1)
            dense_labels = native[iy,ix]
        targets = []
        for i in candidates:
            row = rows[i]
            inside = real & overlaps(row[1:])
            if self.role == "train" and np.any(inside & excluded):
                if memberships is not None and index.starts[i + 1] > index.starts[i]:
                    pixels = memberships.get(i + 1, ())
                    if np.any(excluded.ravel()[pixels] if len(pixels) else False):
                        valid.ravel()[pixels] = False
                        continue
                elif dense_labels is not None:
                    object_pixels = inside & (dense_labels == source["mask_ids"][i])
                    if np.any(object_pixels & excluded):
                        valid &= ~object_pixels
                        continue
                else:
                    valid &= ~inside
                    continue
            yy,xx = np.nonzero(inside & ~excluded)
            if len(xx)==0:
                continue
            lo,hi = np.array([xx.min(),yy.min()]),np.array([xx.max()+1,yy.max()+1])
            if np.min(hi-lo) < 4:
                continue
            if v.close and min(row[3:]-row[1:3])*self.plan.grids[v.source].scale >= 8:
                # Ordinary neighboring labels in a close-up use the preparer's
                # overlap and area limits. The tiny target itself is exempt.
                x0,y0,x1,y1 = row[1:]
                corners = np.float32([[[x0,y0]],[[x0,y1]],[[x1,y1]],[[x1,y0]]])
                projected_area = cv2.contourArea(cv2.perspectiveTransform(corners,source_matrix))
                if len(xx) < .3*projected_area or projected_area >= .9*side*side:
                    continue
            targets.append([row[0],*(lo+hi)/(2*side),*(hi-lo)/side,i])
        return output,real,valid,targets

    def draw(self,index,augment,unrestricted=False):
        side = self.imgsz
        mosaic = augment and random.random()<self.mosaic
        views = [self.views[index]]
        if unrestricted and augment:
            grid = self.plan.grids[views[0].source]
            o = np.array([random.randint(min(0,n-side),max(0,n-side)) for n in grid.shape])
            (y0,y1),(x0,x1) = grid.outline(o)
            views[0] = View(views[0].source,(x0,y0,x1,y1))
        if mosaic:
            views.extend(random.choices(self.views,k=3))
        matrix = transform(self.hyp,side,mosaic) if augment else np.eye(3)
        canvas = cv2.perspectiveTransform(self.xy,np.linalg.inv(matrix)).reshape(side,side,2)
        center = [random.uniform(.5,1.5)*side for _ in range(2)] if mosaic else (0,0)
        image = np.full((side,side,self.channels),114,np.uint8)
        valid = np.zeros((side,side),bool)
        targets = []
        for j,v in enumerate(views):
            low,high = np.asarray(v.bounds[:2]),np.asarray(v.bounds[2:])
            offset = np.zeros(2)
            tile = np.ones_like(valid)
            if mosaic:
                right,bottom = j%2,j//2
                offset = np.asarray(center)-[side*(1-right),side*(1-bottom)]
                tile &= ((canvas[...,0]>=center[0])==bool(right)) & ((canvas[...,1]>=center[1])==bool(bottom))
                tile &= np.all(canvas>=offset,axis=-1) & np.all(canvas<offset+side,axis=-1)
            to_canvas = np.eye(3)
            to_canvas[[0,1],[0,1]] = side/(high-low)
            to_canvas[:2,2] = offset-low*side/(high-low)
            result = self._render(v,matrix@to_canvas,tile)
            if result is False:
                return None
            if result is not None:
                pixels,real,supervised,boxes = result
                image[real] = pixels[real]
                valid |= supervised
                targets.extend(boxes)
        if not any(valid[s//2::s,s//2::s].any() for s in self.strides):
            return None
        if augment:
            image = self.hsv({"img":image})["img"]
        return image,valid,np.asarray(targets,np.float64).reshape(-1,6)

    def __getitem__(self,index):
        train = self.role=="train"
        accept_empty = train and (self.epoch*len(self)+index+1)%20==0
        for attempt in range(17):
            result = self.draw(index,train and attempt<16,unrestricted=accept_empty and self.plan.route=="whole_small")
            if result is None:
                continue
            image,valid,rows = result
            if not len(rows) and train and not accept_empty:
                continue
            side = self.imgsz
            return dict(img=torch.from_numpy(image[...,::-1].transpose(2,0,1).copy()),
                        valid_pixels=torch.from_numpy(valid),cls=torch.from_numpy(rows[:,:1].astype(np.float32)),
                        bboxes=torch.from_numpy(rows[:,1:5].astype(np.float32)),batch_idx=torch.zeros(len(rows)),
                        source_object_ids=torch.from_numpy(rows[:,5].astype(np.int64)),
                        im_file=self.im_files[index],ori_shape=(side,side),resized_shape=(side,side),
                        ratio_pad=((1.,1.),(0.,0.)))
        raise ValueError(f"No usable detection targets at {self.views[index]}")


class SourceMetrics:
    """Pool view predictions and unique original annotation IDs before detection matching."""
    def __init__(self):
        self.sources = {}

    def add(self,validator,preds,batch):
        dataset = validator.dataloader.dataset
        for i,pred in enumerate(preds):
            view = dataset.view_by_file[batch["im_file"][i]]
            gt = validator._prepare_batch(i,batch)
            boxes = pred["bboxes"]
            side = dataset.imgsz
            centers = (.5*(boxes[:,:2]+boxes[:,2:])).long().clamp(0,side-1)
            visible = batch["valid_pixels"][i,centers[:,1],centers[:,0]]
            # Preview hooks see the same visible predictions as the evaluator.
            for key in pred:
                pred[key] = pred[key][visible]
            low,high = torch.as_tensor(view.bounds,device=boxes.device).float().view(2,2)
            def native(x):
                return x.float().reshape(-1,2,2).mul((high-low)/side).add(low).flatten(1)
            detections,objects = self.sources.setdefault(view.source,([],{}))
            detections.append((native(pred["bboxes"]),pred["conf"].float(),pred["cls"]))
            ids = batch["source_object_ids"][batch["batch_idx"]==i].tolist()
            for key,box,cls in zip(ids,native(gt["bboxes"]),gt["cls"]):
                if key in objects:
                    old = objects[key][0]
                    box = torch.cat((torch.minimum(old[:2],box[:2]),torch.maximum(old[2:],box[2:])))
                objects[key] = box,cls

    def flush(self,validator):
        from torchvision.ops import batched_nms
        for source,(detections,objects) in self.sources.items():
            boxes,scores,classes = [torch.cat(a) for a in zip(*detections)]
            keep = batched_nms(boxes,scores,classes,validator.args.iou)
            pred = dict(bboxes=boxes[keep],conf=scores[keep],cls=classes[keep])
            gt = dict(bboxes=torch.stack([b for b,c in objects.values()]) if objects else boxes[:0],
                      cls=torch.stack([c for b,c in objects.values()]) if objects else classes[:0])
            labels = gt["cls"].cpu().numpy()
            validator.metrics.update_stats(dict(**validator._process_batch(pred,gt),target_cls=labels,
                    target_img=np.unique(labels),conf=pred["conf"].cpu().numpy(),pred_cls=pred["cls"].cpu().numpy(),
                    im_name=source))
            validator.seen += 1
        self.sources.clear()


def training_preview(trainer,directory,epoch,limit,confidence,check):
    """Run fixed positive training anchors through EMA without updating validator metrics."""
    import json
    from ultralytics.utils.nms import non_max_suppression
    from pathlib import Path
    ds = trainer.train_loader.dataset
    folder = Path(directory)
    folder.mkdir(parents=True,exist_ok=True)
    images = []
    model = trainer.ema.ema
    dtype = next(model.parameters()).dtype
    with torch.inference_mode():
        for i in range(min(limit,len(ds))):
            check()
            image,valid,_ = ds.draw(i,False)
            input_tensor = torch.from_numpy(image[...,::-1].transpose(2,0,1).copy()).unsqueeze(0)
            output = model(input_tensor.to(device=trainer.device,dtype=dtype)/255.)
            detections = non_max_suppression(output,conf_thres=confidence,nc=len(model.names),end2end=model.end2end)[0]
            boxes = []
            for x1,y1,x2,y2,conf,cls in detections[:,:6].cpu().tolist():
                x,y = int((x1+x2)/2),int((y1+y2)/2)
                if 0<=x<ds.imgsz and 0<=y<ds.imgsz and valid[y,x]:
                    boxes.append(dict(xyxy=[x1,y1,x2,y2],confidence=conf,class_id=int(cls),class_name=model.names[int(cls)]))
            dest = folder/f"training-{i}.png"
            if not dest.is_file() and not cv2.imwrite(str(dest),image):
                raise OSError(f"Could not write training preview {dest}")
            images.append(dict(path=str(dest),boxes=boxes))
    payload = dict(epoch=epoch,scope="training",confidence_threshold=confidence,images=images)
    path = folder/f"epoch_{epoch:04d}.json"
    for target in (path,folder/"latest.json"):
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(payload),encoding="utf-8")
        temp.replace(target)
    return str(path)
