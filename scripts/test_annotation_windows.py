"""Planner and Cellpose batch contracts. Run in the training environment."""
import importlib
from pathlib import Path
import sys

import numpy as np
import pytest

RESOURCES = Path(__file__).resolve().parents[1] / "src/main/resources/python"
sys.path.insert(0,str(RESOURCES))
from annotation_windows import MaskGrid, allocate, plan_source, validation_target


@pytest.mark.parametrize("n,expected",[(15,0),(16,1),(19,4),(20,5),(29,5),(30,6)])
def test_validation_budget(n,expected):
    assert validation_target(n) == expected


def test_two_padded_z_windows():
    layout = plan_source((50,64,64),(32,64,64),[],lambda o:([1],0,1))
    assert layout.capacity == 0
    assert len(layout.windows) == 2
    assert abs(layout.windows[0].origin[0]-layout.windows[1].origin[0]) >= 34


@pytest.mark.parametrize("count,val",[(15,0),(16,1),(19,4),(20,5)])
def test_known_separated_sites(count,val):
    from jdll_roi import LabelRegion
    mask = np.zeros((256,256),np.int32)
    objects = {}
    for i in range(count):
        y,x = 10 + i//5*48,10 + i%5*48
        mask[y,x] = i+1
        objects[i+1] = LabelRegion(1,((y,y+1),(x,x+1)))
    g = MaskGrid("a",mask.shape,(16,16),1,objects,array=mask)
    _,tr,va = allocate(["a"],lambda _:{"a":([g],[g])})
    assert (len(tr),len(va)) == (count-val,val)


def point_grid(key, shape, points, semantic=False):
    from jdll_roi import LabelRegion
    mask = np.zeros(shape,np.int32)
    objects = {}
    for label,y,x in points:
        mask[y,x] = label
        objects[label] = LabelRegion(1,((y,y+1),(x,x+1)))
    return MaskGrid(key,shape,(16,16),1,objects,array=mask,semantic=semantic)


@pytest.mark.parametrize("capacity,held",[(29,0),(30,6)])
def test_real_footprint_capacity_gate(capacity,held):
    grid = point_grid("a",(18,capacity*18),[(i+1,9,9+i*18) for i in range(capacity)])
    _,train,val = allocate(["a"],lambda _:{"a":([grid],[grid])})
    assert len(val)==held and len(train)+len(val)==capacity


@pytest.mark.parametrize("training_count,held_x,expected",[(19,0,17),(15,900,15)])
def test_shared_source_can_validate_at_a_different_scale(monkeypatch, training_count, held_x, expected):
    from types import SimpleNamespace
    import annotation_windows as windows
    def grid(shape, origins, zoom):
        patch = (16,16)
        def outline(origin):
            return tuple((o/zoom,(o+p)/zoom) for o,p in zip(origin,patch))
        return SimpleNamespace(shape=shape,plane=None,patch=patch,boxes={},content=origins,outline=outline)
    train_grid = grid((64,2048),[(0,24*i) for i in range(training_count)],1)
    val_grid = grid((32,1024),[(0,held_x)],.5)
    def known_layout(shape,patch,boxes,origins,**kwargs):
        return windows.Layout(shape,patch,(),32,tuple(windows.Window(o,frozenset({1}),1,1) for o in origins))
    monkeypatch.setattr(windows,"plan_source",known_layout)
    _,train,val = allocate(["a"],lambda _:{"a":([train_grid],[val_grid])})
    assert (len(train),len(val)) == (expected,1)
    assert all(not windows._overlap(t,val[0]) for t in train)


def test_training_only_anchors_match_final_contributors_after_downsampling():
    from jdll_roi import LabelRegion
    patch = (16,16)
    def grids(training):
        result = {}
        for key in ("a","b"):
            mask = np.zeros((48,48),np.int32)
            mask[8:16,8:16] = 1
            if key=="b":
                mask[:] = 0
                mask[8,8] = 1
            bounds = ((8,16),(8,16)) if key=="a" else ((8,9),(8,9))
            scale = 1 if training==("a",) else .5
            grid = MaskGrid(key,mask.shape,patch,scale,{1:LabelRegion(int(mask.sum()),bounds)},array=mask)
            result[key] = [grid],[grid]
        return result
    _,train,val = allocate(["a","b"],grids)
    assert not val and train and {w.source for w in train}=={"a"}
    assert all(w.shape==(48,48) for w in train)


def test_keep_two_whole_validation_sources_before_sharing_any():
    grids = {}
    for key,count in zip("abcd",(14,3,2,1)):
        g = point_grid(key,(132,132),[(i+1,7+i//5*24,7+i%5*24) for i in range(count)])
        grids[key] = [g],[g]
    _,train,val = allocate(grids,lambda _:grids)
    assert {w.source for w in train}=={"a","d"}
    assert {w.source for w in val}=={"b","c"}
    assert (len(train),len(val))==(15,5)


def test_semantic_shortcut_keeps_rare_classes_in_training():
    grids = {}
    for k,classes in zip("abcd",((1,2),(1,2),(3,),(4,))):
        g = point_grid(k,(24,24),[(c,c+4,c+5) for c in classes],semantic=True)
        grids[k] = [g],[g]
    args = dict(classes={1,2,3,4},semantic=True)
    route,train,val=allocate(grids,lambda _:grids,**args)
    assert route=="whole_small" and {"c","d"}<=set(train) and val[0] in "ab"
    assert (route,train,val)==allocate(list(reversed(grids)),lambda _:grids,**args)


def test_native_cellpose_train_only(tmp_path):
    import tifffile
    import torch
    from cellpose import train
    sys.modules["jdll_training_continuation"] = importlib.import_module("training_continuation")
    sys.modules["jdll_cellpose_data"] = importlib.import_module("cellpose_data")
    from jdll_cellpose_data import prepare_dataset
    from jdll_unet.image_reading import image_reading_session
    mask = np.zeros((96,128),np.uint16)
    mask[30:50,35:60] = 3
    mask[60:88,79:100] = 1
    src = tmp_path/"dataset"
    src.mkdir()
    tifffile.imwrite(src/"a.tif",mask.astype(np.float32))
    tifffile.imwrite(src/"a_mask.tif",mask)
    sources = {"train":[(src/"a.tif",src/"a_mask.tif")],"val":[]}
    with image_reading_session() as session:
        records = prepare_dataset(src,tmp_path,[0,0],lambda m:None,lambda:None,sources,
                                  session=session,patch=64)
        p = records["provider"]
        assert p.validation_count == 0 and p.train_count >= 1
        img, targets,valid = p.batch("train",[0],0)
        assert img.shape == (1,2,64,64) and valid.any() and targets[:,0][valid].any()
        y = torch.zeros((1,3,64,64),requires_grad=True)
        all_valid = np.ones_like(valid)
        native = train._loss_fn_seg(targets,y,torch.device("cpu"))
        actual = train._loss_fn_seg(targets,y,torch.device("cpu"),all_valid)
        torch.testing.assert_close(native,actual)
        valid[:,:,:8] = False
        train._loss_fn_seg(targets,y,torch.device("cpu"),valid).backward()
        assert torch.count_nonzero(y.grad[:,:,:,:8]) == 0


def test_cellpose_scores_every_fixed_validation_window():
    from types import SimpleNamespace
    sys.modules["jdll_training_continuation"] = importlib.import_module("training_continuation")
    sys.modules["jdll_cellpose_data"] = importlib.import_module("cellpose_data")
    sys.modules["jdll_devices"] = importlib.import_module("device_selection")
    sys.modules["jdll_validation_control"] = importlib.import_module("validation_control")
    from cellpose_training import regular_validation_fields
    fields = [dict(instances=0) for _ in range(12)]
    fields[2] = dict(instances=1)
    assert regular_validation_fields(fields,SimpleNamespace(planned=True)) == fields
    ordinary = regular_validation_fields(fields,None)
    assert len(ordinary) == 8 and any(field["instances"] for field in ordinary)
    assert regular_validation_fields([],None) == []


def test_cellpose_whole_small_validation_includes_fixed_background_tiles(tmp_path):
    import tifffile
    from contextlib import ExitStack
    sys.modules["jdll_training_continuation"] = importlib.import_module("training_continuation")
    sys.modules["jdll_cellpose_data"] = importlib.import_module("cellpose_data")
    from jdll_cellpose_data import prepare_dataset
    from jdll_unet.image_reading import image_reading_session
    records = []
    for i in range(4):
        labels = np.zeros((96,96),np.uint16)
        for j in range(6):
            y,x = 4+18*(j//3),4+18*(j%3)
            labels[y:y+9,x:x+9] = j+1
        image,mask = tmp_path/f"field{i}.tif",tmp_path/f"labels{i}.tif"
        tifffile.imwrite(image,labels.astype(np.float32))
        tifffile.imwrite(mask,labels)
        records.append((image,mask))
    with ExitStack() as cleanup:
        session = cleanup.enter_context(image_reading_session())
        result = prepare_dataset(tmp_path,tmp_path,[0,0],lambda m:None,lambda:None,
                                 dict(train=records,val=[]),session=session,reference=10,patch=64,cleanup=cleanup)
        provider = result["provider"]
        assert provider.route=="whole_small" and len(provider.train_sources)==3 and provider.validation_count==4
        def held(epoch):
            return provider.batch("val",list(range(provider.validation_count)),epoch)[1]
        assert np.array_equal(held(0),held(2))
        assert np.any(~held(0)[:,0].any(axis=(1,2)))


def test_cellpose_fragment_uses_full_flow_before_rotation_and_reflection(tmp_path):
    from contextlib import ExitStack
    import tifffile
    from cellpose import dynamics
    from jdll_unet.image_reading import image_reading_session
    from annotation_windows import Anchor
    sys.modules["jdll_training_continuation"] = importlib.import_module("training_continuation")
    sys.modules["jdll_cellpose_data"] = importlib.import_module("cellpose_data")
    from jdll_cellpose_data import prepare_dataset

    labels = np.zeros((96,128),np.uint16)
    labels[38:55,12:104] = 1
    image,mask = tmp_path/"field.tif",tmp_path/"field_labels.tif"
    tifffile.imwrite(image,labels.astype(np.float32))
    tifffile.imwrite(mask,labels)
    native = dynamics.masks_to_flows(labels)
    bounds = ((32,64),(40,72))
    crop = tuple(slice(a,b) for a,b in bounds)
    fragment = native[(slice(None),*crop)]
    assert not np.allclose(fragment,dynamics.masks_to_flows(labels[crop]))

    class RightAngle:
        def random(self):
            return 1.0  # Flip X before rotating.
        def uniform(self,lo,hi,size=None):
            if size is not None:
                return np.zeros(size)
            return np.pi/2 if lo==0 else 1.

    with ExitStack() as cleanup:
        session = cleanup.enter_context(image_reading_session())
        provider = prepare_dataset(tmp_path,tmp_path,[0,0],lambda m:None,lambda:None,
                dict(train=[(image,mask)],val=[]),session=session,patch=32,cleanup=cleanup)["provider"]
        anchor = Anchor(image.name,None,(32,40),(32,32),labels.shape,bounds,frozenset({1}))
        _,targets,valid,_ = provider.render(anchor,"train",RightAngle())
        def transform(a):
            return np.rot90(a[:,::-1],k=-1)
        assert valid.all()
        np.testing.assert_array_equal(targets[0],transform(labels[crop]))
        np.testing.assert_allclose(targets[1],transform(-fragment[1]),atol=1e-6)
        np.testing.assert_allclose(targets[2],transform(-fragment[0]),atol=1e-6)


def test_continuation_reuses_coordinates_and_replans_after_annotation_edit(tmp_path,monkeypatch):
    import annotation_windows as windows
    import training_continuation as continuation
    sys.modules["jdll_training_continuation"] = continuation
    from jdll_roi import LabelRegion
    fields = np.zeros((256,256),np.int32)
    stats = {}
    for i in range(16):
        y,x = 10+i//4*48,10+i%4*48
        fields[y,x] = i+1
        stats[i+1] = LabelRegion(1,((y,y+1),(x,x+1)))
    g = MaskGrid("a",fields.shape,(16,16),1,stats,array=fields)
    image,mask = tmp_path/"a",tmp_path/"a_mask"
    image.write_bytes(b"image")
    mask.write_bytes(b"first annotation")
    options = dict(source_paths={"a":(image,mask)})
    run = continuation.TrainingRun(tmp_path/"original",2,None)
    run.source_root = tmp_path
    grid = lambda keys:{"a":([g],[g])}
    route,tr,va = allocate(["a"],grid,run=run,**options)
    run.write_split(dict(route=route))
    run.finish("cancelled")
    child = continuation.TrainingRun(tmp_path/"continued",1,None)
    child.source_root,child.parent = tmp_path,run.directory
    with monkeypatch.context() as m:
        m.setattr(windows,"plan_source",lambda *a,**kw:pytest.fail("compatible split was recomputed"))
        assert allocate(["a"],grid,run=child,**options)==(route,tr,va)
    signature = child.window_history[0]["signature"]
    mask.write_bytes(b"edited annotation")
    allocate(["a"],grid,run=child,**options)
    assert child.window_history[0]["signature"] != signature
    child.finish("complete")


def test_native_cellpose_checkpoint_and_size_fit(tmp_path):
    import tifffile
    for key,name in (("jdll_training_continuation","training_continuation"),
                     ("jdll_validation_control","validation_control"),
                     ("jdll_cellpose_data","cellpose_data"),("jdll_devices","device_selection")):
        sys.modules[key] = importlib.import_module(name)
    from cellpose_training import train_model
    import json
    src, out = tmp_path/"dataset", tmp_path/"out"
    src.mkdir()
    out.mkdir()
    cells = np.zeros((80,96),np.uint16)
    cells[8:25,10:31] = 1
    cells[39:62,56:81] = 2
    tifffile.imwrite(src/"a.tif",cells.astype(np.float32))
    tifffile.imwrite(src/"a_mask.tif",cells)
    class Task:
        cancel_requested = False
        def update(self,**kwargs):
            pass
    path = train_model(dict(dataset=str(src),epochs=2,device="cpu",channels=[0,0]),out,Task(),
                       dict(train=[(src/"a.tif",src/"a_mask.tif")],val=[]))
    assert Path(path) == out/"last.pt" and Path(path+"_size.npy").is_file()
    assert not (out/"best.pt").exists()
    assert not list(out.glob(".cellpose-data-*"))
    assert json.loads((out/"model.json").read_text())["weights"] == "last.pt"
