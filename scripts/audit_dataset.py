"""Audit lokal tanpa mengubah citra atau label."""
import hashlib
import json
import platform
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.fft import dctn
from scipy.spatial.distance import pdist
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/audit'
CLASSES = 'ba ca da dha ga ha ja ka la ma na nga nya pa ra sa ta tha wa ya'.split()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def environment() -> dict:
    versions = dict(python=platform.python_version())
    for line in (ROOT/'requirements.txt').read_text().splitlines():
        if line:
            package = line.split('==')[0]
            try:
                versions[package] = version(package)
            except PackageNotFoundError:
                versions[package] = None
    return versions


def audit():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, hashes = [], []
    for p in sorted((ROOT/'data/dataset/dataset').glob('*/*')):
        with Image.open(p) as im:
            im.load()
            assert im.format == 'JPEG' and im.mode == 'RGB', p
            x = np.asarray(im.convert('L').resize((32,32)), float)
            b = dctn(x)[:8,:8]
            hashes.append((b > np.median(b)).flatten())
            rows.append(dict(path=p.relative_to(ROOT).as_posix(), label=p.parent.name,
                target=CLASSES.index(p.parent.name), width=im.width, height=im.height,
                ratio=im.width/im.height, size=p.stat().st_size, mode=im.mode, format=im.format,
                sha256=sha(p.read_bytes()), pixel_hash=sha(im.tobytes()),
                phash=np.packbits(hashes[-1]).tobytes().hex(), mean=x.mean(), contrast=x.std(),
                border=np.median(x[[0,-1]])))
    d = pd.DataFrame(rows)
    assert len(d)==500 and d.target.value_counts().eq(25).all()
    assert d.sha256.is_unique and d.pixel_hash.is_unique
    def split(ids, fraction):
        return train_test_split(ids, test_size=fraction, random_state=42, stratify=d.target.loc[ids])
    train, rest = split(d.index,.2)
    val, test = split(rest,.5)
    for ids, name in zip((train,val,test),('train','val','test')):
        d.loc[ids,'split'] = name
    assert d.split.value_counts().to_dict()==dict(train=400,val=50,test=50)
    manifest = OUT/'dataset_manifest.csv'
    data = d.to_csv(index=False, lineterminator='\n').encode()
    if manifest.exists() and manifest.read_bytes()!=data:
        raise ValueError('Manifest berubah. Tinjau sebelum membuat seri baru.')
    manifest.write_bytes(data)
    dist = np.rint(pdist(hashes,'hamming')*64).astype(int)
    pairs = []
    sheet = Image.new('RGB',(800,140*((sum(dist<=4)+1)//2)), 'white')
    draw = ImageDraw.Draw(sheet)
    for n,k in enumerate(np.flatnonzero(dist<=4)):
        i,j = [a[k] for a in np.triu_indices(len(d),1)]
        pairs.append(dict(a=d.path[i],b=d.path[j],distance=dist[k],cross=d.split[i]!=d.split[j]))
        for offset,idx in enumerate((i,j)):
            x,y = n%2*400+offset*185,n//2*140
            with Image.open(ROOT/d.path[idx]) as im:
                sheet.paste(im.resize((158,110)),(x,y))
            draw.text((x,y+111),f'{n+1} {d.label[idx]} {d.split[idx]}','black')
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(OUT/'near_duplicate_candidates.csv',index=False)
    sheet.save(OUT/'near_duplicate_review.png')
    summary = dict(manifest=sha(data), pairs=len(pairs), cross=int(pairs.cross.sum()),
        stats=d.describe().to_dict(), counts=pd.crosstab(d.label,d.split).to_dict())
    for name,obj in [('dataset_summary',summary),('environment',environment())]:
        (OUT/f'{name}.json').write_text(json.dumps(obj,indent=2))
    print(sha(data),len(pairs),pairs.cross.sum())


if __name__ == '__main__':
    audit()
