# Pengenalan aksara Jawa dengan MobileNetV2

Eksperimen Computer Vision dan Deep Learning ini membandingkan Adam, RMSprop dan Nadam untuk klasifikasi 20 aksara tulisan tangan. Transfer learning memakai MobileNetV2 dengan bobot ImageNet. Pertanyaan utamanya adalah bagaimana durasi training, proporsi gambar dan adaptasi fitur memengaruhi generalisasi pada dataset kecil.

**Ketiga model demo mengenali 40 dari 50 gambar uji dengan benar.** Pada seed 42 ketiganya menghasilkan label yang sama di seluruh gambar uji, meskipun distribusi softmax berbeda. Hasil ini belum mendukung klaim bahwa satu optimizer lebih unggul secara umum.

| Optimizer | Akurasi baseline | Akurasi final | F1 validasi final | F1 uji final |
|---|---:|---:|---:|---:|
| Adam | 54% | 80% | 65,69% | 80,04% |
| RMSprop | 48% | 80% | 72,44% | 80,04% |
| Nadam | 56% | 80% | 67,14% | 80,04% |

![Akurasi baseline dan model final](results/figures/optimization/perubahan.png)

## Desain penelitian

- **Data** — 500 JPEG, 25 per kelas, split berstrata 400/50/50 dengan seed 42. [Audit dataset](docs/dataset_audit.md).
- **Perbandingan terkontrol** — backbone beku, Dense 256, dropout 0,5, batch 32 dan laju belajar 0,0001. Bandingkan 10 dan 30 epoch serta dua rentang input dengan dan tanpa padding.
- **Optimasi individual** — uji augmentasi, ukuran kepala, dropout dan fine-tuning Conv_1. Checkpoint dipilih berdasarkan loss validasi terendah. Konfigurasi dipilih berdasarkan F1 tertimbang validasi.
- **Evaluasi** — kunci konfigurasi, ulangi seed 42, 123 dan 2026 pada split tetap. Hasil historis berbeda kondisi. Test baseline sudah diketahui dan tiap kelas hanya memiliki 2–3 gambar uji. Identitas penulis tidak tersedia.

[Metodologi](docs/experiment_protocol.md) · [Laporan dan analisis](docs/optimization_report.md) · [Grafik dan tabel](results/README.md) · [Log eksperimen](docs/optimization_progress.md)

## Menelusuri eksperimen

Buka notebook [Adam](notebooks/01_adam_experiment.ipynb), [RMSprop](notebooks/02_rmsprop_experiment.ipynb) atau [Nadam](notebooks/03_nadam_experiment.ipynb). Notebook menampilkan hasil tersimpan dan tidak melatih ulang secara default.

Gunakan Python 3.10.11. Contoh PowerShell untuk lingkungan baru berikut dapat dijalankan dari akar project.

```powershell
py -3.10 -m venv .venv310
$py = ".\.venv310\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m jupyterlab notebooks
```

Ikuti [panduan reproduksi](docs/reproduction.md) untuk melatih dan menguji model. Kode di `scripts/`, metrik di `results/metrics/`, grafik di `results/figures/` dan catatan teknis di `docs/`.

## Demo Streamlit

Sediakan [tiga model yang sesuai](models/README.md), kemudian jalankan `& $py -m streamlit run app.py`. Pilih optimizer dan unggah satu aksara JPG atau PNG. Skor softmax adalah keluaran model untuk satu gambar dan tidak menyatakan akurasi pengujian.

[Dataset](data/README.md), contoh gambar dan bobot model tetap lokal karena izin distribusi belum terverifikasi. Tabel, grafik dan notebook dapat dipelajari tanpa mengakses file tersebut.