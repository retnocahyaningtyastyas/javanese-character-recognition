"""Bangun bagian numerik laporan dari CSV tanpa mengubah metrik."""
from pathlib import Path
import pandas as pd

root=Path(__file__).resolve().parents[1]
metrics=root/'results/metrics'
base=pd.read_csv(metrics/'revised_results.csv').set_index('optimizer')
all_runs=pd.read_csv(metrics/'final.csv')
demo=all_runs[all_runs.seed==42].set_index('optimizer')
sel=pd.read_csv(metrics/'optimization.csv')
classes=pd.read_csv(metrics/'per_class.csv')


def pct(x):
    return f'{100*x:.2f}%'.replace('.',',')


def table(header,rows):
    def line(row):
        return '| '+' | '.join(map(str,row))+' |'
    return '\n'.join([line(header),line(['---']*len(header)),*(line(row) for row in rows)])


summary=table(['Optimizer','Akurasi baseline','Akurasi final','Selisih (poin persentase)','F1 tertimbang uji'],
    [(o,pct(base.loc[o].test_accuracy),pct(r.test_accuracy),f'{100*(r.test_accuracy-base.loc[o].test_accuracy):+.0f}',pct(r.test_f1)) for o,r in demo.iterrows()])
print(summary)
report='''# Laporan optimasi MobileNetV2

## Ringkasan

Baseline menggunakan 400 gambar latih dan 50 gambar untuk masing-masing validasi dan uji. Pada epoch 10 loss validasi semua optimizer masih mencapai minimum. Perubahan utama mencakup durasi, praproses, augmentasi dan adaptasi fitur. Akurasi historis Adam 63%, RMSprop 48% dan Nadam 46% berasal dari kondisi berbeda. Adam historis memakai 1.000 gambar, dua optimizer lain memakai 500 gambar dan 20 epoch. Angka historis tidak menjadi pembanding langsung.

Berikut hasil pada 50 gambar uji yang sama, seed demo 42. Selisih menunjukkan dampak gabungan prosedur optimasi per model. Setiap satu gambar menyumbang dua poin persentase.

'''+summary+'''

![Perubahan](../results/figures/optimization/perubahan.png)

## Eksperimen terkontrol

Semua baris seleksi memakai seed 42 dan split yang sama. Praproses unit berarti 0–1, mobile berarti −1 hingga 1, pad mempertahankan rasio dan mengisi tepi dengan warna piksel kiri atas. Tanpa pad, gambar diubah langsung ke 224 × 224. Setiap kandidat memakai RGB, MobileNetV2 ImageNet, global average pooling, Dense ReLU, dropout, softmax 20 kelas, sparse categorical crossentropy dan batch 32.

Baseline memakai 10 epoch. Eksperimen kepala memakai maksimum 30 epoch pada laju 0,0001. Semua memakai minimum loss validasi, EarlyStopping dengan patience 5 dan pemulihan bobot, penurunan laju faktor 0,5 setelah dua epoch hingga minimum 0,000001. Run baru juga memakai checkpoint, CSVLogger dan TerminateOnNaN. Fitur beku dihitung sekali. Urutan batch diacak dengan NumPy, berbeda dari shuffle TensorFlow notebook lama. Karena itu perbedaan terhadap baseline tidak sepenuhnya mengisolasi durasi.

'''+table(['Optimizer','Praproses','Epoch','Akurasi val','Loss val','F1 val','F1 makro val'],
 [(r.optimizer,r.mode,r.epochs,pct(r.accuracy),round(r.loss,4),pct(r.f1),pct(r.macro)) for r in sel.iloc[:12].itertuples()])+'''

## Optimasi individual

Padding dengan rentang 0–1 menghasilkan F1 validasi tertinggi pada ketiga optimizer dalam perbandingan di atas. Untuk tiap gambar latih, satu varian tetap dengan rotasi hingga 5°, translasi hingga 11 piksel, zoom hingga 5% dan kontras hingga 10% dipakai bergantian per epoch dengan gambar asli. Validasi dan uji tidak diaugmentasi. Contoh visual diperiksa lokal. Tuning kepala dilakukan sebelum fine-tuning agar setiap laju awal Conv_1 memakai kepala terbaik yang sama. Batch 16 tidak diuji karena batch 32 berjalan stabil.

'''+table(['Optimizer','Tahap','Dense','Dropout','Aug.','Laju','Epoch terbaik/aktual','Akurasi val','Loss val','F1 val'],
 [(r.optimizer,r.stage,int(r.units),r.drop,'ya' if r.aug else 'tidak',r.lr,f'{r.best}/{r.epochs}',pct(r.accuracy),round(r.loss,4),pct(r.f1)) for r in sel.iloc[12:].itertuples()])+'''

![Tahap](../results/figures/optimization/tahapan.png)

## Penguncian dan evaluasi

F1 tertimbang validasi menjadi kriteria utama sesuai [protokol](experiment_protocol.md). Dense 256 dengan dropout 0,3 terpilih untuk ketiganya. Adam mempertahankan backbone beku karena membuka Conv_1 sedikit menurunkan F1 validasi. RMSprop dan Nadam meningkat ketika Conv_1 dan kepala dilatih bersama pada laju 0,00001 selama lima epoch tambahan. BatchNormalization tetap beku. Adam dan Nadam memakai augmentasi, RMSprop memakai data asli. Normalisasi tertanam dalam model final.

'''+table(['Run terpilih','F1 validasi','Epoch total','Detik fit','Parameter','Akurasi latih','Loss latih','Akurasi val','Loss val'],
 [(r.id,pct(r.f1),r.total_epochs,round(r.total_seconds,2),r.params,pct(r.train_accuracy),round(r.train_loss,4),pct(r.accuracy),round(r.loss,4)) for r in demo.itertuples()])+'''

Durasi mencakup fit kepala dan bila berlaku fine-tuning dengan cache, tanpa ekstraksi fitur, evaluasi atau pencarian kandidat. Metrik latih dihitung ulang pada data asli di checkpoint terpilih.

'''+table(['Optimizer','Seed','Akurasi uji','Loss uji','Presisi','Recall','F1 tertimbang','F1 makro'],
 [(r.optimizer,r.seed,pct(r.test_accuracy),round(r.test_loss,4),pct(r.test_precision),pct(r.test_recall),pct(r.test_f1),pct(r.test_macro)) for r in all_runs.itertuples()])+'''

### Variasi tiga seed pada split tetap

'''+table(['Optimizer','Rerata akurasi','SD sampel','Rerata F1','SD F1'],
 [(o,pct(g.test_accuracy.mean()),pct(g.test_accuracy.std()),pct(g.test_f1.mean()),pct(g.test_f1.std())) for o,g in all_runs.groupby('optimizer')])+'''

SD mengukur variasi training pada split tetap. Seed 42 ditetapkan untuk demo sebelum melihat hasil uji. Ketiga konfigurasi akhir berbeda sehingga hasilnya tidak menentukan optimizer terbaik secara umum.

### F1 per kelas pada seed 42

'''+table(['Kelas','Jumlah','Adam','RMSprop','Nadam'],
 [(c,int(g.support.iloc[0]),*[pct(g.set_index('optimizer').loc[o,'f1-score']) for o in demo.index]) for c,g in classes.groupby('kelas')])+'''

Lihat [presisi dan recall tiap kelas](../results/metrics/per_class.csv), [seluruh konfigurasi](../results/metrics/optimization.csv), [hasil sembilan model](../results/metrics/final.csv) dan [galeri](../results/README.md).

## Batas interpretasi

Setiap kelas hanya diwakili dua atau tiga gambar uji. Baseline test telah dilihat sebelum optimasi. Pemilihan berulang pada 50 gambar validasi dapat menyesuaikan konfigurasi terlalu erat ke sampel tersebut. Tidak ada dataset eksternal independen dengan izin terverifikasi. Identitas penulis tidak tersedia. [Audit](dataset_audit.md) tidak menemukan bukti cukup untuk mengubah split. Validasi silang dilewati untuk membatasi biaya CPU dan mempertahankan perbandingan split tetap.
'''
target=root/'docs/optimization_report.md'
marker='## Implementasi dan verifikasi'
old=target.read_text('utf8') if target.exists() else ''
target.write_text(report+('\n'+marker+old.split(marker,1)[1] if marker in old else ''),'utf8')
