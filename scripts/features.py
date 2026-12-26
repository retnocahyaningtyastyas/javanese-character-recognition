"""Cache keluaran backbone beku untuk training CPU berurutan."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras as K
from PIL import Image, ImageOps, ImageEnhance
from audit_dataset import ROOT, OUT, CLASSES, sha

tf.config.threading.set_intra_op_parallelism_threads(6)
tf.config.threading.set_inter_op_parallelism_threads(1)
K.utils.set_random_seed(42)
tf.config.experimental.enable_op_determinism()
manifest = OUT/'dataset_manifest.csv'
digest = sha(manifest.read_bytes())
df = pd.read_csv(manifest)
work = ROOT/'results/optimization'/digest[:12]
work.mkdir(parents=True,exist_ok=True)
modes = ['unit','mobile','unit_pad','mobile_pad']


def pixels(path, mode, aug=False):
    with Image.open(ROOT/path) as im:
        im = im.convert('RGB')
        im = ImageOps.pad(im,(224,224),color=im.getpixel((0,0))) if mode.endswith('pad') else im.resize((224,224))
        if aug:
            rng = np.random.default_rng(int(sha(path.encode())[:8],16)+42)
            a,b,c,z,q = rng.uniform(-1,1,5)
            im = im.rotate(5*a,Image.Resampling.BICUBIC,translate=(11*b,11*c),fillcolor=im.getpixel((0,0)))
            d = round(224*(1+.05*z))
            im = im.resize((d,d))
            im = ImageOps.expand(im,10,fill=im.getpixel((0,0)))
            u = (d+20-224)//2
            im = ImageEnhance.Contrast(im.crop((u,u,u+224,u+224))).enhance(1+.1*q)
        return np.asarray(im,dtype='float32')


def raw(split,mode,aug=False):
    assert not aug or split=='train'
    return np.stack([pixels(p,mode,aug) for p in df.path[df.split==split]])


def backbone():
    net = K.applications.MobileNetV2(input_shape=(224,224,3),include_top=False,weights='imagenet')
    net.trainable=False
    return net


def norm(x,mode):
    return K.applications.mobilenet_v2.preprocess_input(x) if mode.startswith('mobile') else x/255.


def cache(mode,split,aug=False):
    assert split!='test'
    path=work/f'{mode}_{split}_{aug}.npz'
    if not path.exists():
        net=backbone()
        cut=net.get_layer('Conv_1').input
        model=K.Model(net.input,[cut,K.layers.GlobalAveragePooling2D()(net.output)])
        x=norm(raw(split,mode,aug),mode)
        mid,feat=model.predict(x,batch_size=16,verbose=0)
        assert np.isfinite(feat).all()
        tmp=path.with_suffix('.tmp.npz')
        np.savez(tmp,mid=mid,feat=feat)
        tmp.replace(path)
        K.backend.clear_session()
        print('cache',path.name,feat.shape,flush=True)
    return path


if __name__=='__main__':
    for mode in modes:
        for split in ['train','val']:
            cache(mode,split)
