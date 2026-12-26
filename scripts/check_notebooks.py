"""Eksekusi notebook publik di memori tanpa menyimpan output atau training."""
from pathlib import Path
import os
import sys
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
for key in ['JUPYTER_RUNTIME_DIR','IPYTHONDIR','JUPYTER_CONFIG_DIR','MPLCONFIGDIR']:
    os.environ[key] = str(root / '.local' / key)
os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH']
paths = sorted((root / 'notebooks').glob('*experiment.ipynb'))
assert len(paths) == 3
for p in paths:
    nb = nbformat.read(p, as_version=4)
    nbformat.validate(nb)
    assert 'RUN_TRAINING = False' in nb.cells[1].source
    NotebookClient(nb, timeout=120, kernel_name='python3').execute(cwd=str(p.parent))
    assert sum('image/png' in o.get('data',{}) for o in nb.cells[1].outputs) == 2
    print(p.name,'OK')
