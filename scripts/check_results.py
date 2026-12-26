"""Validasi independen artefak lokal terhadap tabel publik."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss

root = Path(__file__).resolve().parents[1]
res = root / 'results'
manifest = res / 'audit/dataset_manifest.csv'
work = res / 'optimization' / sha256(manifest.read_bytes()).hexdigest()[:12]
data = pd.read_csv(manifest)
table = pd.read_csv(res / 'metrics/final.csv')
choices = pd.read_csv(res / 'metrics/optimization.csv')
active = json.loads((root / 'models/active.json').read_text())
truth = data.loc[data.split == 'test', 'target'].to_numpy()
assert len(truth) == 50 and len(table) == 9 and len(choices) == 30
assert set(choices.seed) == {42}
for opt, group in table.groupby('optimizer'):
    assert set(group.seed) == {42, 123, 2026}
    demo = group.loc[group.seed == 42].iloc[0]
    assert demo.id == active[opt]['id']
    assert np.isclose(demo.f1, choices.loc[choices.optimizer == opt, 'f1'].max())
    model = opt.lower() + '_model.keras'
    archive = root / 'models/baseline' / model
    assert archive.read_bytes() == next((res / 'experiments' / opt.lower()).glob('*/*.keras')).read_bytes()
    for r in group.itertuples():
        folder = work / r.location
        probs = np.load(folder / 'test.npy')
        assert sha256((folder / 'model.keras').read_bytes()).hexdigest() == r.hash
        assert np.isclose(accuracy_score(truth, probs.argmax(1)), r.test_accuracy)
        assert np.isclose(f1_score(truth, probs.argmax(1), average='weighted'), r.test_f1)
        assert np.isclose(log_loss(truth, probs), r.test_loss)
        assert (folder / manifest.name).read_bytes() == manifest.read_bytes()
runs = list(work.glob('*/*/*/status.json'))
for status in runs:
    assert json.loads(status.read_text()) == 'complete'
    path = status.parent
    for name in ['experiment_config.json','metrics.json','training_history.csv','best.keras',
                 'classification_report.txt','confusion_matrix.png','training_performance.png']:
        assert (path / name).is_file(), path
    h = pd.read_csv(path / 'training_history.csv')
    assert h.val_loss.argmin()+1 == json.loads((path / 'metrics.json').read_text())['best']
print(len(runs), 'run lengkap, 9 hasil uji dan 3 arsip terverifikasi')
