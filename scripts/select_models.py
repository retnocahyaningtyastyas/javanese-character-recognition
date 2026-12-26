"""Kunci keputusan tanpa inferensi pada test."""
from train import (K, ROOT, CLASSES, work, opts, labels, read, save, train,
                   note, rank, score, raw, pd, sha, manifest, df, environment)
import shutil


def baseline(opt):
    source=next((ROOT/'results/experiments'/opt.lower()).glob('*/*.keras'))
    path=work/'baseline'/opt/source.parent.name
    path.mkdir(parents=True,exist_ok=True)
    if (path/'metrics.json').exists():
        return read(path/'metrics.json')
    net=K.models.load_model(source,compile=False)
    pred=net.predict(raw('val','unit')/255.,batch_size=16,verbose=0)
    row=dict(id=path.relative_to(work).as_posix(),optimizer=opt,mode='unit',
             seed=42,stage='baseline',epochs=10,best=10,**score(labels['val'],pred,path))
    assert abs(row['loss']-float(pd.read_csv(source.with_name('training_history.csv')).val_loss.iloc[-1]))<.0001
    shutil.copyfile(source,path/'best.keras')
    shutil.copyfile(source.with_name('training_history.csv'),path/'training_history.csv')
    save(path/'metrics.json',row)
    K.backend.clear_session()
    return row


def variant(r,seed):
    if r['stage']=='04_fine':
        parent=variant(read(work/read(work/r['id']/'experiment_config.json')['parent']/'metrics.json'),seed)
        return train(r['optimizer'],r['mode'],'06_repeat_ft',seed,r['units'],r['drop'],r['aug'],parent,r['lr'],5)
    return train(r['optimizer'],r['mode'],'06_repeat',seed,r['units'],r['drop'],r['aug'])


def select():
    if (work/'locked.json').exists():
        return
    assert all(sha((ROOT/r.path).read_bytes())==r.sha256 for r in df.itertuples())
    rows=read(work/'first.json')
    bases={o:baseline(o) for o in opts}
    for opt in opts:
        mode=max((r for r in rows if r['optimizer']==opt),key=rank)['mode']
        aug=train(opt,mode,'03_aug',aug=True)
        rows.append(aug)
        use=max((r for r in rows if r['optimizer']==opt),key=rank)['aug']
        for units,drop in [(256,.3),(128,.5)]:
            rows.append(train(opt,mode,'05_tuning',units=units,drop=drop,aug=use))
    for opt in opts:
        parent=max((r for r in rows if r['optimizer']==opt),key=rank)
        for lr in (1e-5,5e-6):
            rows.append(train(opt,parent['mode'],'04_fine',42,parent['units'],parent['drop'],
                              parent['aug'],parent,lr,5))
    chosen=[]
    for opt in opts:
        best=max((r for r in rows if r['optimizer']==opt),key=rank)
        chosen.append(best if best['f1']>bases[opt]['f1'] else bases[opt])
    pd.DataFrame([*bases.values(),*rows]).to_csv(work/'selection.csv',index=False)
    save(work/'choice.json',chosen)
    note('Pilihan seed 42 dikunci berdasarkan validasi. Ulangan memakai konfigurasi tetap.')
    repeats=[variant(r,s) for r in chosen if r['stage']!='baseline' for s in (123,2026)]
    save(work/'locked.json',chosen+repeats)
    note('Daftar evaluasi terkunci. Tidak ada pemilihan berdasarkan test.')


if __name__=='__main__':
    select()
