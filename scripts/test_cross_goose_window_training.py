import json
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/main/resources/python"))
import annotation_windows
from training_continuation import train_dense
from jdll_cross_goose import train


@pytest.mark.parametrize("count",[1,4])
def test_managed_cross_goose(tmp_path,count):
    root = tmp_path/"data"
    root.mkdir()
    files = []
    for i in range(count):
        labels = np.zeros((48,48),np.uint16)
        for j in range(6):
            y,x = 5+12*(j//3),5+12*(j%3)
            labels[y:y+7,x:x+7]=j+1
        image,mask = root/f"field{i}.tif",root/f"mask{i}.tif"
        tifffile.imwrite(image,(labels>0).astype(np.uint8)*120)
        tifffile.imwrite(mask,labels)
        files.append([str(image),str(mask)])
    (root/"jdll-source-pairs.json").write_text(json.dumps(dict(train=files,val=[])))
    dest=tmp_path/"model"
    result=train_dense(train,dict(model_name="test",dataset_path=str(root),output_dir=str(dest),model_dir=str(dest),
                       starting_point="scratch",architecture="default",device="cpu",epochs=1,steps_per_epoch=1,
                       batch_size=1,val_batch_size=1,patch_size=32,val_patch_size=32,n_samples=12,n_steps=2,
                       previews=True,seed=16))
    assert Path(result["last_checkpoint"]).is_file()
    assert bool(result["best_checkpoint"]) == (count == 4)
    assert (dest/"previews/latest.json").is_file()
