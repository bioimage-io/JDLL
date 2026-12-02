import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/main/resources/python"))
import training_continuation
sys.modules.setdefault("jdll_training_continuation",training_continuation)
from stardist_data import automatic_pairs, mask_statistics
from stardist_windows import ScaledView,prepare
from annotation_windows import MaskGrid


def test_direct_folder_split_counts_original_positive_sources():
    pairs = [(f"{i}.tif", f"{i}_labels.tif") for i in range(8)]
    positives = set(pairs[:5])
    assert automatic_pairs(pairs, positives.__contains__, .2) == (pairs, [])
    positives.add(pairs[5])
    train, val = automatic_pairs(pairs, positives.__contains__, .2)
    assert len(val) == 2 and set(val) <= positives
    assert not set(train).intersection(val) and set(train + val) == set(pairs)
    assert automatic_pairs(pairs, positives.__contains__, .2) == (train, val)


class Source:
    def __init__(self,path,mask):
        self.store = SimpleNamespace(channels=1)
        self.image = self.mask = path
        self.labels = mask
        self.shape = mask.shape
        self.analysis = mask_statistics(mask)
    def raw(self,mask):
        return self.labels
    def normalized(self,region):
        return self.labels[region].astype(np.float32)[...,None]


@pytest.mark.parametrize("shape,patch",[((19,32),(16,16)),((11,19,32),(8,16,16))])
def test_stardist_model_grid_labels_padding_and_ownership(shape,patch):
    a = np.arange(np.prod(shape)).reshape(shape)
    src = Source(Path("a"),a%13)
    grid = MaskGrid("a",shape,patch,.6,{})
    origin = np.array([-3]*len(shape))
    val = tuple((1.,4.) for _ in shape)
    field = ScaledView(src,grid,origin,patch,mask=True,planned=True,held=[val])
    out = field[...]
    valid = field.validity((slice(None),)*len(shape))
    for i in np.ndindex(*patch):
        center = (origin+np.array(i)+.5)/grid.zoom
        native = tuple(np.floor(center).astype(int))
        real = np.all(center>=0) and np.all(center<shape)
        assert out[i] == (a[native]%13 if real else 0)
        assert valid[i] == (real and not np.all((center>.5)&(center<4.5)))


@pytest.mark.parametrize("unit,expected", [("pixels",32.),("micrometers",64.)])
def test_stardist_training_and_validation_read_different_source_footprints(tmp_path,unit,expected):
    import json
    masks = []
    for i,d in enumerate((40,80,120,100)):
        file = tmp_path/f"{i}.npy"
        a = np.zeros((256,256),np.int32)
        a[25:25+d,25:25+d] = 4
        np.save(file,a)
        masks.append(SimpleNamespace(source=Source(file,a)))
    run = SimpleNamespace(source_root=tmp_path)
    p = tmp_path/"parent"
    p.mkdir()
    (p/"model_metadata.json").write_text(json.dumps({"instance_scale":{"dimensions":2,"model_space_p50":32,
        "measure":"equivalent_circle_diameter","size_unit":unit}}))
    tx,ty,vx,vy,_,ref,_ = prepare(masks[:3],masks[3:],{"train_patch_size":[256,256]},p,
            lambda l,i:{"diameter":[40.,80.,120.,100.][i]},lambda *a:None,run,False,print,lambda:None)
    assert ref["model_space_p50"] == expected
    assert ref["nominal_scale"] == expected/80
    assert all(abs(y.grid.zoom[0]-expected/80)<.002 for y in ty)
    assert abs(vy[0].grid.zoom[0]-expected/100)<.002
    for image,mask in zip(tx+vx,ty+vy):
        assert image[:40,:24].shape==(40,24,1)
        assert np.any(mask[...])
