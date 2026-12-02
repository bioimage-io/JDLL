"""Exercise the same managed Python entry point that JDLL injects into Appose."""
import json
import sys
from pathlib import Path
from dataclasses import asdict

import numpy as np
import pytest
import torch
import tifffile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/main/resources/python"))
import annotation_windows
from training_continuation import train_dense
from jdll_unet import train
from jdll_unet.config import ArchitectureConfig
from jdll_unet.model import build_unet


@pytest.mark.parametrize("sources,size,expected",[(1,24,"windows"),(4,24,"whole_small"),(1,144,"windows")])
def test_managed_training(tmp_path,sources,size,expected):
    root = tmp_path/"data"
    root.mkdir()
    files = []
    for i in range(sources):
        labels = np.zeros((size,size),dtype=np.uint8)
        labels[3::6,3::6] = 1
        image,mask = root/f"source{i}.tif",root/f"mask{i}.tif"
        tifffile.imwrite(image,labels.astype(np.float32))
        tifffile.imwrite(mask,labels)
        files.append([str(image),str(mask)])
    (root/"jdll-source-pairs.json").write_text(json.dumps(dict(train=files,val=[])))
    base = tmp_path/"base"
    base.mkdir()
    arch = ArchitectureConfig(name="resenc-tiny-2d",dimensions="2d",depth=2,channels=(4,8),
                              encoder_blocks=(1,1),input_channels=1,normalization="batch")
    cfg = dict(format="jdll-unet",format_version=1,task="binary_semantic",architecture_config=asdict(arch),
               label_values=[1],normalization={"type":"none"},
               training=dict(starting_point="scratch",learning_rate=.003,base_learning_rate=.003))
    (base/"config.json").write_text(json.dumps(cfg))
    torch.save(dict(state_dict=build_unet(arch).state_dict(),architecture_config=asdict(arch),model_config=cfg),
               base/"model.pt")
    dest=tmp_path/"model"
    result=train_dense(train,dict(model_name="test",dataset_path=str(root),output_dir=str(dest),
                       starting_point="fine_tune",base_model=str(base),device="cpu",epochs=1,steps_per_epoch=1,
                       effective_batch_size=1,patch_size=(16,16),task="binary_semantic",preview_count=1))
    split=json.loads((dest/"split.json").read_text())
    assert split["route"] == expected
    assert bool(split["val"]) == (sources == 4 or size==144)
    assert (dest/"weights_best.pt").exists() == bool(split["val"])
    assert (dest/"weights_last.pt").exists() and (dest/"previews/latest.json").exists()
    preview = json.loads((dest/"previews/latest.json").read_text())
    assert preview["scope"] == ("validation" if split["val"] else "training")


def test_managed_volume_preserves_native_grid(tmp_path):
    from jdll_unet import infer
    labels = np.zeros((22,96,96),np.uint8)
    labels[3::5,4::8,4::8] = 1
    image = tmp_path/"volume.tif"
    mask = tmp_path/"volume_mask.tif"
    for path,array in ((image,labels.astype(np.float32)),(mask,labels)):
        tifffile.imwrite(path,array,metadata={"axes":"ZYX"},photometric="minisblack")
    (tmp_path/"jdll-source-pairs.json").write_text(json.dumps(dict(train=[[str(image),str(mask)]],val=[])))
    dest=tmp_path/"model"
    result=train_dense(train,dict(model_name="volume",dataset_path=str(tmp_path),output_dir=str(dest),
                       architecture="resenc-tiny-3d",device="cpu",epochs=1,steps_per_epoch=1,
                       batch_size=1,effective_batch_size=1,patch_size=[8,16,16],task="binary_semantic",preview_count=1))
    split=json.loads((dest/"split.json").read_text())
    assert split["route"]=="windows" and split["windows"]["val"]
    assert all(len(a["native_bounds"])==3 for a in split["windows"]["val"])
    assert Path(result["model_path"]).is_file() and (dest/"weights_best.pt").is_file()
    prediction = infer(dict(model_path=result["model_path"],device="cpu"),labels.astype(np.float32))
    assert prediction["outputs"]["mask"].shape==labels.shape


def test_cancel_rebuild_roi_indexes_and_continue_from_matched_checkpoint(tmp_path):
    import struct
    import xml.etree.ElementTree as ET
    import shutil
    from jdll_roi import open_index

    root = tmp_path/"originals"
    root.mkdir()
    for i in range(4):
        labels = np.zeros((24,24),np.uint8)
        labels[5:15,6:16] = 1
        tifffile.imwrite(root/f"field{i}.tif", labels)
        (root/f"field{i}.xml").write_text('<area name="tumor" x="6" y="5" width="10" height="10"/>')

    def prepare(directory):
        directory.mkdir()
        pairs = []
        for image in sorted(root.glob("*.tif")):
            xml = image.with_suffix(".xml")
            box = ET.parse(xml).getroot().attrib
            x,y,w,h = (int(box[k]) for k in ("x","y","width","height"))
            runs = np.array([[0,row,x,x+w,1] for row in range(y,y+h)],dtype="<i4")
            rows = np.clip(np.arange(25)-y,0,h).astype("<i4")
            index = np.array([[i,x+w] for i in range(h)],dtype="<i4")
            header = json.dumps(dict(shape=[24,24],source=str(xml),objects=[dict(name="tumor",runs=h)])).encode()
            mask = directory/f"{image.stem}.jroi"
            mask.write_bytes(b"JDROI001"+struct.pack(">I",len(header))+header+runs.tobytes()+rows.tobytes()+index.tobytes())
            pairs.append([str(image),str(mask)])
        (directory/"jdll-source-pairs.json").write_text(json.dumps(dict(train=pairs,val=[])))
        return str(directory)

    options = dict(model_name="roi",device="cpu",architecture="resenc-tiny-2d",task="binary_semantic",
                   patch_size=[16,16],epochs=2,steps_per_epoch=1,batch_size=1,effective_batch_size=1,
                   _jdll_source_root=str(root))
    cache = tmp_path/"first-job"
    parent,child = tmp_path/"parent",tmp_path/"child"
    def cancel_after_checkpoint(event):
        return not (event["type"]=="progress" and event.get("epoch")==1 and event.get("last_checkpoint_path"))
    result = train_dense(train,dict(options,dataset_path=prepare(cache),output_dir=str(parent)),
                         task=cancel_after_checkpoint)
    assert result["cancelled"]
    info = json.loads((parent/"continuation.json").read_text())
    assert info["status"]=="cancelled" and info["checkpoints"]["best"]["epoch"]==1
    open_index.cache_clear()
    shutil.rmtree(cache)
    train_dense(train,dict(options,epochs=1,dataset_path=prepare(tmp_path/"second-job"),output_dir=str(child),
                           starting_point="fine_tune",base_model=str(parent)))
    state = json.loads((child/"continuation.json").read_text())
    assert state["status"]=="complete" and Path(state["parent"])==parent
    assert state["checkpoints"]["last"]["epoch"]==2
    assert state["validation"]==info["validation"]
    split = (child/"split.json").read_text()
    assert json.loads(split)["val"]==json.loads((parent/"split.json").read_text())["val"]
    assert ".jroi" not in split and "first-job" not in split
