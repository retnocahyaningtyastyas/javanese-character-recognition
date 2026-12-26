"""Eksperimen sekuensial. Jalankan ulang untuk melewati run yang selesai."""
import json
import shutil
import time
import uuid
from datetime import datetime
import psutil
from sklearn.metrics import classification_report, confusion_matrix, log_loss
from features import (K, tf, np, pd, Image, ROOT, OUT, CLASSES, work, cache,
                      df, raw, manifest, digest, backbone, modes, sha, pixels)
from audit_dataset import environment

opts = ['Adam','RMSprop','Nadam']
progress = ROOT/'docs/optimization_progress.md'
labels = {s:df.target[df.split==s].to_numpy() for s in ('train','val','test')}


def note(message):
    print(message,flush=True)
    with progress.open('a',encoding='utf8') as f:
        f.write(f'- {datetime.now():%Y-%m-%d %H:%M} {message}\n')


def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def score(y,p,folder):
    """Simpan evaluasi satu split dengan urutan kelas tetap."""
    assert p.shape==(len(y),20) and np.allclose(p.sum(1),1,atol=1e-5)
    pred=p.argmax(1)
    report=classification_report(y,pred,target_names=CLASSES,zero_division=0,output_dict=True)
    save(folder/'report.json',report)
    (folder/'classification_report.txt').write_text(classification_report(
        y,pred,target_names=CLASSES,zero_division=0,digits=4))
    pd.DataFrame(confusion_matrix(y,pred),index=CLASSES,columns=CLASSES).to_csv(folder/'matrix.csv')
    w=report['weighted avg']
    return dict(accuracy=report['accuracy'],loss=log_loss(y,p),precision=w['precision'],
                recall=w['recall'],f1=w['f1-score'],macro=report['macro avg']['f1-score'])


def rank(r):
    return r['f1'],r['accuracy'],r['macro'],-r['loss']


def cached(mode,split,aug,fine):
    with np.load(cache(mode,split,aug)) as f:
        return f['mid' if fine else 'feat']


def train(opt,mode,stage,seed=42,units=256,drop=.5,aug=False,parent=None,lr=.0001,epochs=30):
    fine=parent is not None
    cfg=dict(optimizer=opt,mode=mode,stage=stage,seed=seed,units=units,drop=drop,aug=aug,
             parent=parent and parent['id'],lr=lr,epochs=epochs,batch=32,manifest=digest,
             backbone='MobileNetV2 ImageNet',trainable='Conv_1 + head' if fine else 'head',
             augmentation='rotation5 translation11px zoom5% contrast10% alternating' if aug else 'none',
             callbacks=dict(monitor='val_loss',early=5,restore=True,reduce=2,factor=.5,
                            minimum=1e-6,checkpoint='best.keras',csv=True,terminate_nan=True))
    key=sha(json.dumps(cfg,sort_keys=True).encode())[:16]
    pointer=work/(key+'.json')
    if pointer.exists():
        return read(work/read(pointer)/'metrics.json')
    folder=work/stage/opt/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
    folder.mkdir(parents=True)
    rid=folder.relative_to(work).as_posix()
    save(folder/'experiment_config.json',dict(cfg,id=rid,env=environment()))
    shutil.copyfile(manifest,folder/'dataset_manifest.csv')
    save(folder/'status.json','running')
    x=cached(mode,'train',False,fine)
    v=cached(mode,'val',False,fine)
    extra=cached(mode,'train',True,fine) if aug else None
    K.backend.clear_session()
    K.utils.set_random_seed(seed)
    if fine:
        head=K.models.load_model(work/parent['id']/'best.keras',compile=False)
        net=backbone()
        tail=K.Model(net.get_layer('Conv_1').input,net.output,name='tail')
        tail.trainable=True
        for layer in tail.layers:
            layer.trainable=layer.name=='Conv_1'
        inp=K.Input(x.shape[1:])
        model=K.Model(inp,head(K.layers.GlobalAveragePooling2D()(tail(inp,training=False))))
        assert any('Conv_1' in w.path for w in model.trainable_weights)
    else:
        model=K.Sequential([K.Input((1280,)),K.layers.Dense(units,activation='relu'),
                            K.layers.Dropout(drop),K.layers.Dense(20,activation='softmax')],name='head')
    model.compile(getattr(K.optimizers,opt)(learning_rate=lr),'sparse_categorical_crossentropy',metrics=['accuracy'])
    cb=K.callbacks
    callbacks=[cb.EarlyStopping(patience=5,restore_best_weights=True),
        cb.ReduceLROnPlateau(factor=.5,patience=2,min_lr=1e-6),
        cb.ModelCheckpoint(str(folder/'best.keras'),save_best_only=True),
        cb.CSVLogger(str(folder/'training_history.csv')),cb.TerminateOnNaN()]
    def batches():
        rng=np.random.default_rng(seed)
        for epoch in range(epochs):
            ids=rng.permutation(len(x))
            data=extra if aug and epoch%2==0 else x
            for i in range(0,len(ids),32):
                idx=ids[i:i+32]
                yield data[idx],labels['train'][idx]
    spec=(tf.TensorSpec((None,*x.shape[1:]),tf.float32),tf.TensorSpec((None,),tf.int64))
    ds=tf.data.Dataset.from_generator(batches,output_signature=spec).repeat()
    start=time.perf_counter()
    hist=model.fit(ds,steps_per_epoch=13,epochs=epochs,validation_data=(v,labels['val']),
                   callbacks=callbacks,verbose=0).history
    seconds=time.perf_counter()-start
    assert np.isfinite(hist['loss']).all()
    model=K.models.load_model(folder/'best.keras',compile=False)
    p=model(v,training=False).numpy()
    np.save(folder/'validation.npy',p)
    row=dict(id=rid,optimizer=opt,stage=stage,mode=mode,seed=seed,units=units,drop=drop,aug=aug,
             lr=lr,epochs=len(hist['loss']),best=int(np.argmin(hist['val_loss']))+1,
             seconds=seconds,ram_free=psutil.virtual_memory().available,disk_free=shutil.disk_usage(work).free,
             **score(labels['val'],p,folder))
    save(folder/'metrics.json',row)
    save(folder/'status.json','complete')
    save(pointer,rid)
    note(f"{rid} {mode} F1 validasi {row['f1']:.4f}, {row['epochs']} epoch, {seconds:.1f} s")
    return row


def first():
    smoke=train(opts[0],modes[0],'00_smoke',epochs=1)
    assert smoke['epochs']==1
    rows=[]
    for i,mode in enumerate(modes):
        for opt in opts:
            rows.append(train(opt,mode,'02_preprocessing' if i else '01_extended'))
    save(work/'first.json',rows)
    sheet=Image.new('RGB',(900,600))
    for i,p in enumerate(df[df.split=='train'].groupby('label').first().path):
        for j in (0,1):
            im=Image.fromarray(pixels(p,'unit',j).astype('uint8'))
            sheet.paste(im.resize((110,110)),((i%4*2+j)*112,i//4*120))
    sheet.save(OUT/'augmentation.png')


if __name__=='__main__':
    first()
