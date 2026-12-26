"""Evaluasi model lengkap setelah penguncian konfigurasi."""
import shutil
from train import (K, ROOT, work, read, save, note, CLASSES, labels, score, raw,
                   backbone, sha, manifest, df, pd, np, environment)


def assemble(r):
    part=K.models.load_model(work/r['id']/'best.keras',compile=False)
    if r['stage']=='baseline':
        return part
    net=backbone()
    head=part
    if 'fine' in r['stage'] or r['stage'].endswith('_ft'):
        net.get_layer('Conv_1').set_weights(part.get_layer('tail').get_layer('Conv_1').get_weights())
        head=part.get_layer('head')
    inp=K.Input((224,224,3))
    x=K.layers.Rescaling(1/127.5,-1)(inp) if r['mode'].startswith('mobile') else K.layers.Rescaling(1/255.)(inp)
    return K.Model(inp,head(K.layers.GlobalAveragePooling2D()(net(x,training=False))))


def evaluate(r):
    src=work/r['id']
    out=work/'07_final'/r['optimizer']/src.name
    out.mkdir(exist_ok=True,parents=True)
    if (out/'metrics.json').exists():
        return read(out/'metrics.json')
    K.backend.clear_session()
    path=out/'model.keras'
    if not path.exists():
        assemble(r).save(path)
    model=K.models.load_model(path,compile=False)
    def infer(split):
        x=raw(split,r['mode'])
        if r['stage']=='baseline':
            x/=255.
        return model.predict(x,batch_size=16,verbose=0)
    p=infer('val')
    if r['stage']!='baseline':
        np.testing.assert_allclose(p,np.load(src/'validation.npy'),atol=2e-5,rtol=1e-4)
    assert np.mean(p.argmax(1)==labels['val'])==r['accuracy']
    # Gunakan fitur asli tanpa augmentasi. Uji kesetaraan jalur penuh di validasi.
    from train import cached
    fine=r['stage'] in ('04_fine','06_repeat_ft')
    if r['stage']=='baseline':
        tr=infer('train')
    else:
        part=K.models.load_model(src/'best.keras',compile=False)
        tr=part.predict(cached(r['mode'],'train',False,fine),batch_size=16,verbose=0)
    parent=read(work/read(src/'experiment_config.json')['parent']/'metrics.json') if fine else {}
    r=dict(r,total_epochs=r['epochs']+parent.get('epochs',0),
           total_seconds=r.get('seconds',0)+parent.get('seconds',0),parent=parent.get('id'))
    pred=infer('test')
    metrics=score(labels['test'],pred,out)
    np.save(out/'test.npy',pred)
    from sklearn.metrics import log_loss
    row={**r,**{'test_'+k:v for k,v in metrics.items()},'params':model.count_params(),
         'train_accuracy':float(np.mean(tr.argmax(1)==labels['train'])),
         'train_loss':log_loss(labels['train'],tr),'hash':sha(path.read_bytes()),
         'location':out.relative_to(work).as_posix()}
    for name in ['experiment_config.json','training_history.csv']:
        if (src/name).exists():
            shutil.copyfile(src/name,out/name)
    shutil.copyfile(manifest,out/manifest.name)
    save(out/'metrics.json',row)
    note(f"Evaluasi {r['id']} akurasi {metrics['accuracy']:.2%}")
    return row


if __name__=='__main__':
    locked=read(work/'locked.json')
    assert all(sha((ROOT/r.path).read_bytes())==r.sha256 for r in df.itertuples())
    rows=[evaluate(r) for r in locked]
    pd.DataFrame(rows).to_csv(work/'final.csv',index=False)
    active={}
    for r in rows:
        if r['seed']!=42:
            continue
        name=r['optimizer'].lower()+'_model.keras'
        dest=ROOT/'models'/name
        baseline=next((ROOT/'results/experiments'/r['optimizer'].lower()).glob('*/*.keras'))
        backup=ROOT/'models/baseline'/name
        backup.parent.mkdir(exist_ok=True)
        if not backup.exists():
            assert dest.read_bytes()==baseline.read_bytes()
            shutil.copyfile(dest,backup)
        assert backup.read_bytes()==baseline.read_bytes()
        if sha(dest.read_bytes())!=r['hash']:
            assert dest.read_bytes()==backup.read_bytes()
            tmp=dest.with_suffix('.tmp.keras')
            shutil.copyfile(work/r['location']/'model.keras',tmp)
            assert sha(tmp.read_bytes())==r['hash']
            tmp.replace(dest)
        active[r['optimizer']]=dict(id=r['id'],sha256=r['hash'],mode=r['mode'],
            embedded=r['stage']!='baseline',classes=CLASSES)
    save(ROOT/'models/active.json',active)
    note('Model aktif terverifikasi dengan SHA-256. Backup baseline utuh.')
