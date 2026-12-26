"""Pembacaan hasil publik tanpa dataset atau TensorFlow."""
from pathlib import Path
import pandas as pd
from IPython.display import display, Image

ROOT=Path(__file__).resolve().parents[1]


def show(opt: str):
    """Tampilkan baseline, seleksi, ulangan dan evaluasi per kelas."""
    for file,title in [('revised_results','Baseline terstandar'),('optimization','Seleksi pada validasi'),
                       ('final','Evaluasi terkunci'),('per_class','Rincian kelas seed 42')]:
        data=pd.read_csv(ROOT/f'results/metrics/{file}.csv')
        print(title)
        display(data.loc[data.optimizer==opt].dropna(axis=1,how='all').round(4))
    for name in ('training_performance','confusion_matrix'):
        display(Image(filename=str(ROOT/f'results/figures/optimization/{opt}_{name}.png')))


def rerun(opt: str):
    """Reproduksi satu eksperimen terkontrol menggunakan cache bila tersedia."""
    from train import train
    return train(opt,'unit','01_extended')
