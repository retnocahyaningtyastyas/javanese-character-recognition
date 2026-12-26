"""Periksa daftar publikasi tanpa membuat repository pada akar project."""
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image

root=Path(__file__).resolve().parents[1]
(root/'.local').mkdir(exist_ok=True)
with TemporaryDirectory(dir=root/'.local') as tmp:
    subprocess.run(['git','init','-q','--bare',tmp],check=True)
    base=['git','--git-dir',tmp,'--work-tree',str(root)]
    files=subprocess.check_output(base+['ls-files','--others','--exclude-standard'],cwd=root,text=True).splitlines()
    protected=['.venv310/a','.venv/a','models/a.keras','models/a.h5','data/data.png','samples/a.jpg',
               'results/audit/x','results/optimization/x','notebooks/a_backup.ipynb','.streamlit/secrets.toml','.env']
    assert subprocess.check_output(base+['check-ignore',*protected],cwd=root,text=True).splitlines()==protected
for f in files:
    p=root/f
    assert p.stat().st_size<5_000_000 and p.suffix.lower() not in ('.zip','.h5','.keras','.jpg','.pyc','.env'),f
    if p.suffix=='.png':
        with Image.open(p) as img:
            img.verify()
    if p.suffix in ['.ipynb','.md','.py']:
        text=p.read_text('utf-8-sig')
        assert 'C:\\\\Users' not in text and 'D:\\\\KULIAH' not in text,f
        if p.suffix=='.py':
            compile(text,f,'exec')
            continue
        if p.suffix=='.ipynb':
            n=json.loads(text)
            text='\n'.join(''.join(c['source']) for c in n['cells'] if c['cell_type']=='markdown')
            for c in n['cells']:
                if any('image/png' in o.get('data',{}) for o in c.get('outputs',[])):
                    assert c['id'] in ['10','34','36']
        for link in re.findall(r'\]\(([^)]+)\)',text):
            if not link.startswith(('http','#')):
                assert (p.parent/link.split('#')[0]).resolve().relative_to(root).as_posix() in files,(p,link)
print(len(files),'berkas kandidat publikasi. Proteksi dan tautan lokal OK.')
print('\n'.join(files))
