import sys
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/main/resources/python"))
from ultralytics.utils.loss import v8DetectionLoss
from yolo_window_loss import WindowDetectionLoss


def criterion_fixture(reg_max):
    model = torch.nn.Module()
    model.conv = torch.nn.Linear(1,1)
    model.args = SimpleNamespace(box=7.5, cls=.5, dfl=1.5)
    model.model = [SimpleNamespace(stride=torch.tensor([8.]), nc=2, reg_max=reg_max)]
    torch.manual_seed(42)
    preds = dict(feats=[torch.zeros(2, 8, 8, 8)], scores=torch.randn(2, 2, 64, requires_grad=True),
                 boxes=torch.rand(2, 4*reg_max, 64, requires_grad=True))
    batch = dict(batch_idx=torch.tensor([0,1]), cls=torch.tensor([0.,1.]),
                 bboxes=torch.tensor([[.5,.5,.5,.5],[.5,.5,.5,.5]]))
    return model, preds, batch


@pytest.mark.parametrize("topk,topk2,reg_max", [(10,None,16), (7,1,1)])
def test_native_equivalence_and_no_gradient_on_ignored_rows(topk,topk2,reg_max):
    model,preds,batch = criterion_fixture(reg_max)
    native = v8DetectionLoss(model,topk,topk2)
    custom = WindowDetectionLoss(model,topk,topk2)
    batch["valid_pixels"] = torch.ones(2,64,64,dtype=torch.bool)
    assert torch.equal(native(preds,batch)[0],custom(preds,batch)[0])
    batch["valid_pixels"][0,:,:32] = False
    result, loss, _ = custom.get_assigned_targets_and_loss(preds,batch)
    ignored = (torch.arange(64) % 8) < 4
    assert not result[0][0,ignored].any()
    loss.sum().backward()
    for key in ["scores","boxes"]:
        assert not preds[key].grad[0,:,ignored].any()
    assert preds["scores"].grad[0,:,~ignored].abs().sum() > 0
    # Fewer eligible anchors than either native top-k must remain valid.
    batch["valid_pixels"][0] = False
    batch["valid_pixels"][0,36,36] = True
    assert torch.isfinite(custom(preds,batch)[0]).all()


@pytest.mark.parametrize("count",[1,4,6])
def test_stock_yolo_can_load_planned_checkpoint(tmp_path,count):
    import cv2
    import numpy as np
    from ultralytics import YOLO
    from yolo_data import trainer_class
    for role in ["train","val"]:
        (tmp_path/"images"/role).mkdir(parents=True)
    records = {}
    for i in range(count):
        image = tmp_path/f"specimen_{i}.png"
        pixels = np.random.default_rng(i).integers(0,255,(96,96),dtype=np.uint8)
        assert cv2.imwrite(str(image),pixels)
        boxes = [[0,x,y,x+8,y+8] for x,y in [(10,12),(30,12),(50,20),(14,37),(34,48),(70,75)]]
        records[image.name] = dict(image=str(image),annotation=str(tmp_path/"masks.txt"),shape=[96,96],boxes=boxes)
        if count==6:
            records[image.name]["role"] = "val" if i==0 else "train"
    (tmp_path/"jdll_detection_sources.json").write_text(json.dumps(records))
    yaml = tmp_path/"data.yaml"
    yaml.write_text(f"path: {tmp_path.as_posix()}\ntrain: images/train\nval: images/val\nnames: ['cell']\n")
    cls = trainer_class(yaml,None,lambda **message:None,lambda:False)
    model = YOLO("yolo26n.yaml")
    model.train(data=str(yaml),imgsz=64,trainer=cls,epochs=1,batch=2,workers=0,device="cpu",amp=False,
                plots=False,project=str(tmp_path/"output"),name="native",verbose=False)
    trainer = model.trainer
    assert trainer.last.exists()
    assert trainer.best.exists()==(count>1)
    export = YOLO(str(trainer.last))
    assert export.model.model[-1].nc==1
    if count == 1:
        from yolo_windows import training_preview
        path = training_preview(trainer, tmp_path/"previews", 1, 1, .25, lambda: None)
        preview = json.loads(Path(path).read_text())
        assert preview["scope"] == "training" and Path(preview["images"][0]["path"]).exists()


@pytest.mark.parametrize("annotation",["roi","tif","png"])
def test_shared_object_uses_polygon_support(monkeypatch,tmp_path,annotation):
    import numpy as np
    import jdll_roi
    from yolo_windows import DetectionWindows, Plan
    from yolo_data import Sources
    labels = np.zeros((32,32),np.uint16)
    labels[4:22,4:7] = 40000
    labels[4,4:22] = 40000
    source = dict(shape=[32,32], image="field", annotation="field.xml", boxes=[[0,4,4,22,22]])
    reader = Sources()
    if annotation=="roi":
        source["roi_index"]="index"
    else:
        path = tmp_path/f"labels.{annotation}"
        if annotation=="tif":
            import tifffile
            tifffile.imwrite(path,labels,compression="deflate")
        else:
            from PIL import Image
            Image.fromarray(labels).save(path)
        source.update(annotation=str(path),mask_ids=[40000])
    plan = Plan({"field":source}, 32, lambda:None)
    monkeypatch.setattr(reader,"region_pixels",lambda p,lo,hi,c: np.zeros(tuple((hi-lo)[::-1])+(3,),np.uint8))
    hyp = SimpleNamespace(mosaic=0, hsv_h=0, hsv_s=0, hsv_v=0)
    ds = DetectionWindows(plan,reader,"train",hyp,3)
    from yolo_windows import View
    view = View("field",(0,0,32,32))
    roi = np.flatnonzero(labels)
    monkeypatch.setattr(jdll_roi,"open_index", lambda p: SimpleNamespace(starts=[0,18],patch_memberships=lambda *a:{1:roi}))
    def render(box):
        plan.holdouts = {"field":[box]}
        return ds._render(view,np.eye(3),np.ones((32,32),bool))
    _,_,valid,targets = render((15,10,19,14))
    assert len(targets)==1 and valid[7,5] and not valid[11,16]
    _,_,valid,targets = render((4,10,6,14))
    assert targets==[] and not valid[7,5] and valid[8,9]


def test_contact_limit_and_detector_locations(monkeypatch):
    import numpy as np
    from yolo_windows import DetectionWindows, Plan, View
    src = dict(shape=[40,40],image="field",annotation="field.txt",boxes=[[0,12,12,18,18]])
    plan = Plan({"field":src},40,lambda:None)
    reader = SimpleNamespace(region_pixels=lambda p,lo,hi,c: np.zeros(tuple((hi-lo)[::-1])+(3,),np.uint8))
    hyp = SimpleNamespace(mosaic=0,hsv_h=0,hsv_s=0,hsv_v=0)
    ds = DetectionWindows(plan,reader,"train",hyp,3,strides=(8,16))
    view = View("field",(0,0,40,40))
    tile = np.ones((40,40),bool)
    plan.holdouts = {"field":[(0,0,4,40)]}
    assert ds._render(view,np.eye(3),tile)[2].sum()==1440
    plan.holdouts["field"].append((4,0,5,1))
    assert ds._render(view,np.eye(3),tile) is False
    valid = np.zeros_like(tile)
    monkeypatch.setattr(ds,"_render",lambda *a:(np.zeros((40,40,3),np.uint8),tile,valid,[]))
    valid[8,8] = True
    assert ds.draw(0,False) is not None
    valid[:]=False
    valid[6,6] = True
    assert ds.draw(0,False) is None


def test_tiny_box_crossing_multiple_cores_gets_a_native_closeup():
    import numpy as np
    from yolo_windows import BoxGrid, closeups, View
    grid = BoxGrid(dict(shape=[64,512],boxes=[[0,4,10,500,12]]),64)
    assert grid.content((0,0))[2]==1
    parent = View("field",(0,0,64,64))
    view, = closeups(parent,grid,64)
    lo,hi = np.reshape(view.bounds,(2,2))
    assert view.close and np.all(lo>=0) and np.all(hi<=64)
    assert 64*2/(hi[0]-lo[0])==pytest.approx(12)


def test_source_metrics_merge_overview_and_closeup():
    from yolo_windows import SourceMetrics, View
    metrics = SourceMetrics()
    views = {"a":View("slide",(0,0,64,64)),"b":View("slide",(16,16,48,48),True)}
    boxes = [torch.tensor([[24.,24,40,40]]),torch.tensor([[16.,16,48,48]])]
    out = []
    validator = SimpleNamespace(dataloader=SimpleNamespace(dataset=SimpleNamespace(view_by_file=views,imgsz=64)),
        _prepare_batch=lambda i,b:dict(bboxes=boxes[i],cls=torch.tensor([0.])),seen=0,args=SimpleNamespace(iou=.5),
        metrics=SimpleNamespace(update_stats=out.append))
    def match(pred,gt):
        assert torch.equal(pred["bboxes"],boxes[0]) and torch.equal(gt["bboxes"],boxes[0])
        return {}
    validator._process_batch = match
    preds = [dict(bboxes=b,conf=torch.tensor([.9]),cls=torch.tensor([0.])) for b in boxes]
    metrics.add(validator,preds,dict(im_file=["a","b"],valid_pixels=torch.ones(2,64,64,dtype=torch.bool),
                                    source_object_ids=torch.tensor([7,7]),batch_idx=torch.arange(2)))
    metrics.flush(validator)
    assert validator.seen==1 and len(out[0]["target_cls"])==len(out[0]["conf"])==1
