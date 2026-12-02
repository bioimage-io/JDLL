"""Run with the StarDist Pixi environment to exercise its native targets and losses."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/main/resources/python"))
tf = pytest.importorskip("tensorflow")
from stardist.models import Config2D, Config3D, StarDist2D, StarDist3D
from stardist_validation import crop_batch, data_generator, install_window_losses


@pytest.mark.parametrize("dim", [2,3])
def test_validity_matches_native_and_removes_only_ignored_gradients(dim):
    config, model_type = (Config2D,StarDist2D) if dim==2 else (Config3D,StarDist3D)
    patch = (32,)*dim
    model = model_type(config(grid=(2,)*dim, train_patch_size=patch, train_background_reg=.1,
                              unet_n_filter_base=4,unet_n_depth=1,
                              train_tensorboard=False),name="test",basedir=None)
    model.prepare_for_training()
    image = np.zeros(patch+(1,),np.float32)
    label = np.zeros(patch,np.uint16)
    label[(slice(8,24),)*dim]=1
    generator = data_generator(model,[image],[label],1,1,foreground_prob=0,sample_ind_cache=False)
    inputs,(prob,dist) = generator[0]
    original = list(model.keras_model.loss)
    install_window_losses(model)
    for i,target in enumerate((prob,dist)):
        native = tf.constant(target)
        p = tf.Variable(tf.fill(tuple(target.shape[:-1])+(1 if i==0 else target.shape[-1]-1,),.3))
        valid = np.ones(target.shape[:-1]+(1,),np.float32)
        def loss(mask):
            packed = np.concatenate((target,mask),axis=-1) if i else np.where(mask,target,-1.)
            return tf.reduce_mean(model.keras_model.loss[i](tf.constant(packed),p))
        with tf.GradientTape() as tape:
            baseline = tf.reduce_mean(original[i](native,p))
        expected = tape.gradient(baseline,p)
        with tf.GradientTape() as tape:
            actual = loss(valid)
        np.testing.assert_allclose(actual,baseline,rtol=1e-5)
        np.testing.assert_allclose(tape.gradient(actual,p),expected,rtol=1e-5,atol=1e-7)
        valid[:,0]=0
        with tf.GradientTape() as tape:
            result = loss(valid)
        gradient = tape.gradient(result,p).numpy()
        assert np.isfinite(result.numpy()) and not np.any(gradient[:,0])
        assert np.any(gradient[:,1])
        assert float(loss(np.zeros_like(valid)))==0
    valid = np.ones(prob.shape,np.float32)
    valid[:,0] = 0
    targets = [np.where(valid,prob,-1), np.concatenate((dist,valid),axis=-1)]
    assert np.isfinite(model.keras_model.train_on_batch(inputs,targets)).all()
    assert np.isfinite(model.keras_model.test_on_batch(inputs,targets)).all()


def test_shape_completion_aligns_validity_after_cropping():
    model = StarDist2D(Config2D(grid=(2,2), train_patch_size=(32,32), train_shape_completion=True,
        train_completion_crop=4,unet_n_filter_base=4,unet_n_depth=1,train_tensorboard=False),name="shape",basedir=None)
    model.prepare_for_training()
    install_window_losses(model)
    a = np.zeros((32,32),np.int32)
    a[6:22,8:20]=1
    valid = np.ones_like(a,dtype=bool)
    valid[8:11,10:15]=False
    class Labels:
        def __getitem__(self,region):
            return a[region]
        def validity(self,region):
            return valid[region]
    inputs,(prob,dist),_ = crop_batch(model,[a[...,None].astype(np.float32)],[Labels()],[(0,(0,0))])
    expected = valid[4:-4:2,4:-4:2]
    np.testing.assert_array_equal(prob[0,...,0]>=0,expected)
    np.testing.assert_array_equal(dist[0,...,-1]>0,expected)
    assert np.isfinite(model.keras_model.train_on_batch(inputs,[prob,dist])).all()
