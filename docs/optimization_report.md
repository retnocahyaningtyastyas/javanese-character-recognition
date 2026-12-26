# Laporan optimasi MobileNetV2

## Ringkasan

Baseline menggunakan 400 gambar latih dan 50 gambar untuk masing-masing validasi dan uji. Pada epoch 10 loss validasi semua optimizer masih mencapai minimum. Perubahan utama mencakup durasi, praproses, augmentasi dan adaptasi fitur. Akurasi historis Adam 63%, RMSprop 48% dan Nadam 46% berasal dari kondisi berbeda. Adam historis memakai 1.000 gambar, dua optimizer lain memakai 500 gambar dan 20 epoch. Angka historis tidak menjadi pembanding langsung.

Berikut hasil pada 50 gambar uji yang sama, seed demo 42. Selisih menunjukkan dampak gabungan prosedur optimasi per model. Setiap satu gambar menyumbang dua poin persentase.

| Optimizer | Akurasi baseline | Akurasi final | Selisih (poin persentase) | F1 tertimbang uji |
| --- | --- | --- | --- | --- |
| Adam | 54,00% | 80,00% | +26 | 80,04% |
| RMSprop | 48,00% | 80,00% | +32 | 80,04% |
| Nadam | 56,00% | 80,00% | +24 | 80,04% |

![Perubahan](../results/figures/optimization/perubahan.png)

## Eksperimen terkontrol

Semua baris seleksi memakai seed 42 dan split yang sama. Praproses unit berarti 0–1, mobile berarti −1 hingga 1, pad mempertahankan rasio dan mengisi tepi dengan warna piksel kiri atas. Tanpa pad, gambar diubah langsung ke 224 × 224. Setiap kandidat memakai RGB, MobileNetV2 ImageNet, global average pooling, Dense ReLU, dropout, softmax 20 kelas, sparse categorical crossentropy dan batch 32.

Baseline memakai 10 epoch. Eksperimen kepala memakai maksimum 30 epoch pada laju 0,0001. Semua memakai minimum loss validasi, EarlyStopping dengan patience 5 dan pemulihan bobot, penurunan laju faktor 0,5 setelah dua epoch hingga minimum 0,000001. Run baru juga memakai checkpoint, CSVLogger dan TerminateOnNaN. Fitur beku dihitung sekali. Urutan batch diacak dengan NumPy, berbeda dari shuffle TensorFlow notebook lama. Karena itu perbedaan terhadap baseline tidak sepenuhnya mengisolasi durasi.

| Optimizer | Praproses | Epoch | Akurasi val | Loss val | F1 val | F1 makro val |
| --- | --- | --- | --- | --- | --- | --- |
| Adam | unit | 10 | 40,00% | 2.2734 | 36,52% | 39,11% |
| RMSprop | unit | 10 | 40,00% | 2.2579 | 36,50% | 38,58% |
| Nadam | unit | 10 | 34,00% | 2.2879 | 31,77% | 33,26% |
| Adam | unit | 30 | 62,00% | 1.4502 | 57,93% | 59,83% |
| RMSprop | unit | 30 | 60,00% | 1.4657 | 55,54% | 56,12% |
| Nadam | unit | 30 | 62,00% | 1.4718 | 57,93% | 59,83% |
| Adam | mobile | 30 | 62,00% | 1.4703 | 58,53% | 61,17% |
| RMSprop | mobile | 30 | 60,00% | 1.4766 | 55,44% | 58,04% |
| Nadam | mobile | 30 | 62,00% | 1.4736 | 58,53% | 61,17% |
| Adam | unit_pad | 30 | 64,00% | 1.5273 | 61,63% | 62,53% |
| RMSprop | unit_pad | 30 | 62,00% | 1.5482 | 59,62% | 60,86% |
| Nadam | unit_pad | 30 | 64,00% | 1.5296 | 61,76% | 62,64% |

## Optimasi individual

Padding dengan rentang 0–1 menghasilkan F1 validasi tertinggi pada ketiga optimizer dalam perbandingan di atas. Untuk tiap gambar latih, satu varian tetap dengan rotasi hingga 5°, translasi hingga 11 piksel, zoom hingga 5% dan kontras hingga 10% dipakai bergantian per epoch dengan gambar asli. Validasi dan uji tidak diaugmentasi. Contoh visual diperiksa lokal. Tuning kepala dilakukan sebelum fine-tuning agar setiap laju awal Conv_1 memakai kepala terbaik yang sama. Batch 16 tidak diuji karena batch 32 berjalan stabil.

| Optimizer | Tahap | Dense | Dropout | Aug. | Laju | Epoch terbaik/aktual | Akurasi val | Loss val | F1 val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adam | 02_preprocessing | 256 | 0.5 | tidak | 0.0001 | 30/30 | 62,00% | 1.5114 | 58,50% |
| RMSprop | 02_preprocessing | 256 | 0.5 | tidak | 0.0001 | 30/30 | 58,00% | 1.5274 | 54,26% |
| Nadam | 02_preprocessing | 256 | 0.5 | tidak | 0.0001 | 30/30 | 62,00% | 1.5146 | 58,38% |
| Adam | 03_aug | 256 | 0.5 | ya | 0.0001 | 30/30 | 64,00% | 1.5436 | 62,23% |
| Adam | 05_tuning | 256 | 0.3 | ya | 0.0001 | 30/30 | 68,00% | 1.3543 | 65,69% |
| Adam | 05_tuning | 128 | 0.5 | ya | 0.0001 | 30/30 | 48,00% | 1.8899 | 44,77% |
| RMSprop | 03_aug | 256 | 0.5 | ya | 0.0001 | 30/30 | 62,00% | 1.564 | 58,14% |
| RMSprop | 05_tuning | 256 | 0.3 | tidak | 0.0001 | 30/30 | 66,00% | 1.3512 | 63,71% |
| RMSprop | 05_tuning | 128 | 0.5 | tidak | 0.0001 | 30/30 | 42,00% | 1.9217 | 36,95% |
| Nadam | 03_aug | 256 | 0.5 | ya | 0.0001 | 30/30 | 64,00% | 1.5336 | 62,60% |
| Nadam | 05_tuning | 256 | 0.3 | ya | 0.0001 | 30/30 | 68,00% | 1.3534 | 66,27% |
| Nadam | 05_tuning | 128 | 0.5 | ya | 0.0001 | 30/30 | 46,00% | 1.9049 | 42,41% |
| Adam | 04_fine | 256 | 0.3 | ya | 1e-05 | 5/5 | 68,00% | 1.2412 | 65,54% |
| Adam | 04_fine | 256 | 0.3 | ya | 5e-06 | 5/5 | 68,00% | 1.2937 | 65,54% |
| RMSprop | 04_fine | 256 | 0.3 | tidak | 1e-05 | 5/5 | 74,00% | 1.2243 | 72,44% |
| RMSprop | 04_fine | 256 | 0.3 | tidak | 5e-06 | 5/5 | 68,00% | 1.282 | 65,46% |
| Nadam | 04_fine | 256 | 0.3 | ya | 1e-05 | 5/5 | 70,00% | 1.2455 | 67,14% |
| Nadam | 04_fine | 256 | 0.3 | ya | 5e-06 | 5/5 | 68,00% | 1.296 | 65,54% |

![Tahap](../results/figures/optimization/tahapan.png)

## Penguncian dan evaluasi

F1 tertimbang validasi menjadi kriteria utama sesuai [protokol](experiment_protocol.md). Dense 256 dengan dropout 0,3 terpilih untuk ketiganya. Adam mempertahankan backbone beku karena membuka Conv_1 sedikit menurunkan F1 validasi. RMSprop dan Nadam meningkat ketika Conv_1 dan kepala dilatih bersama pada laju 0,00001 selama lima epoch tambahan. BatchNormalization tetap beku. Adam dan Nadam memakai augmentasi, RMSprop memakai data asli. Normalisasi tertanam dalam model final.

| Run terpilih | F1 validasi | Epoch total | Detik fit | Parameter | Akurasi latih | Loss latih | Akurasi val | Loss val |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 05_tuning/Adam/20261226_112447_dd62d4 | 65,69% | 30 | 9.16 | 2591060 | 87,25% | 0.9253 | 68,00% | 1.3543 |
| 04_fine/RMSprop/20261226_112622_00fe7f | 72,44% | 35 | 14.79 | 2591060 | 91,25% | 0.7271 | 74,00% | 1.2243 |
| 04_fine/Nadam/20261226_112638_cb0f27 | 67,14% | 35 | 16.3 | 2591060 | 88,50% | 0.8093 | 70,00% | 1.2455 |

Durasi mencakup fit kepala dan bila berlaku fine-tuning dengan cache, tanpa ekstraksi fitur, evaluasi atau pencarian kandidat. Metrik latih dihitung ulang pada data asli di checkpoint terpilih.

| Optimizer | Seed | Akurasi uji | Loss uji | Presisi | Recall | F1 tertimbang | F1 makro |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Adam | 42 | 80,00% | 1.0687 | 84,10% | 80,00% | 80,04% | 77,87% |
| RMSprop | 42 | 80,00% | 0.9507 | 84,10% | 80,00% | 80,04% | 77,87% |
| Nadam | 42 | 80,00% | 0.9504 | 84,10% | 80,00% | 80,04% | 77,87% |
| Adam | 123 | 78,00% | 1.0314 | 83,93% | 78,00% | 77,64% | 75,26% |
| Adam | 2026 | 82,00% | 1.0304 | 87,67% | 82,00% | 81,76% | 80,02% |
| RMSprop | 123 | 80,00% | 0.9062 | 84,77% | 80,00% | 79,70% | 77,31% |
| RMSprop | 2026 | 82,00% | 0.9061 | 85,50% | 82,00% | 81,90% | 80,31% |
| Nadam | 123 | 80,00% | 0.9293 | 85,00% | 80,00% | 79,89% | 78,07% |
| Nadam | 2026 | 82,00% | 0.9295 | 87,00% | 82,00% | 82,10% | 80,19% |

### Variasi tiga seed pada split tetap

| Optimizer | Rerata akurasi | SD sampel | Rerata F1 | SD F1 |
| --- | --- | --- | --- | --- |
| Adam | 80,00% | 2,00% | 79,81% | 2,07% |
| Nadam | 80,67% | 1,15% | 80,67% | 1,23% |
| RMSprop | 80,67% | 1,15% | 80,55% | 1,19% |

SD mengukur variasi training pada split tetap. Seed 42 ditetapkan untuk demo sebelum melihat hasil uji. Ketiga konfigurasi akhir berbeda sehingga hasilnya tidak menentukan optimizer terbaik secara umum.

### F1 per kelas pada seed 42

| Kelas | Jumlah | Adam | RMSprop | Nadam |
| --- | --- | --- | --- | --- |
| ba | 2 | 66,67% | 66,67% | 66,67% |
| ca | 2 | 100,00% | 100,00% | 100,00% |
| da | 3 | 80,00% | 80,00% | 80,00% |
| dha | 2 | 66,67% | 66,67% | 66,67% |
| ga | 3 | 100,00% | 100,00% | 100,00% |
| ha | 2 | 50,00% | 50,00% | 50,00% |
| ja | 3 | 100,00% | 100,00% | 100,00% |
| ka | 3 | 80,00% | 80,00% | 80,00% |
| la | 2 | 50,00% | 50,00% | 50,00% |
| ma | 3 | 100,00% | 100,00% | 100,00% |
| na | 3 | 85,71% | 85,71% | 85,71% |
| nga | 2 | 40,00% | 40,00% | 40,00% |
| nya | 3 | 100,00% | 100,00% | 100,00% |
| pa | 3 | 66,67% | 66,67% | 66,67% |
| ra | 3 | 100,00% | 100,00% | 100,00% |
| sa | 2 | 80,00% | 80,00% | 80,00% |
| ta | 2 | 66,67% | 66,67% | 66,67% |
| tha | 2 | 50,00% | 50,00% | 50,00% |
| wa | 2 | 100,00% | 100,00% | 100,00% |
| ya | 3 | 75,00% | 75,00% | 75,00% |

Lihat [presisi dan recall tiap kelas](../results/metrics/per_class.csv), [seluruh konfigurasi](../results/metrics/optimization.csv), [hasil sembilan model](../results/metrics/final.csv) dan [galeri](../results/README.md).

## Batas interpretasi

Setiap kelas hanya diwakili dua atau tiga gambar uji. Baseline test telah dilihat sebelum optimasi. Pemilihan berulang pada 50 gambar validasi dapat menyesuaikan konfigurasi terlalu erat ke sampel tersebut. Tidak ada dataset eksternal independen dengan izin terverifikasi. Identitas penulis tidak tersedia. [Audit](dataset_audit.md) tidak menemukan bukti cukup untuk mengubah split. Validasi silang dilewati untuk membatasi biaya CPU dan mempertahankan perbandingan split tetap.

## Implementasi dan verifikasi

### Pembacaan kesalahan

Pada seed 42 semua model memilih kelas yang sama pada 50 masukan. Vektor softmax berbeda, sehingga loss uji juga berbeda. Ada satu ba terbaca nga, satu la terbaca ya dan satu ta terbaca ha. Kedua sa dikenali dengan benar tetapi satu aksara lain juga diprediksi sa. F1 nga hanya 0,40. Dengan dua gambar per kelas ini, tinjauan penulis baru lebih berguna daripada membuat klaim berdasarkan selisih kecil.

### Struktur dan perubahan

| Lokasi | Perubahan dan alasan |
|---|---|
| scripts/audit_dataset.py dan docs/dataset_audit.md | Verifikasi integritas dan manifest sebelum training |
| scripts/features.py, train.py, select_models.py, evaluate.py | Cache fitur CPU, logging, resume, seleksi validasi, penyatuan dan evaluasi model |
| scripts/plots.py, report.py, notebook_results.py | Visualisasi, laporan dan tampilan notebook dari CSV |
| scripts/check_demo.py, check_repo.py, check_results.py, check_notebooks.py | Uji integrasi, publikasi, artefak dan notebook |
| notebooks/01_adam_experiment.ipynb, 02_rmsprop_experiment.ipynb, 03_nadam_experiment.ipynb | Pembaca hasil dan reproduksi opsional. Keluaran baseline berupa grafik dan tabel dipertahankan. Salinan lengkap lokal di .local/notebooks |
| results/metrics/optimization.csv, final.csv, per_class.csv dan results/figures/optimization | Seleksi, replikasi, kelas dan 12 grafik baru. CSV dan grafik baseline tetap utuh |
| results/audit, results/optimization | Artefak privat, ID run, hash, cache, laporan dan riwayat epoch. best.keras memuat kepala atau bagian akhir jaringan sesuai tahap. Model lengkap tersimpan di 07_final |
| app.py dan models/active.json | Padding, verifikasi versi SHA-256, cache dan normalisasi model. style.css tetap |
| models/ dan models/baseline/ | Tiga model aktif dan salinan baseline, semuanya privat |
| .gitignore, requirements.txt, .venv310 | Pembatasan publikasi dan dependensi Python 3.10. runtime.txt tetap python-3.10 |
| README.md, results/README.md, models/README.md, data/README.md, samples/README.md | Panduan baru dan penghapusan pengulangan dokumentasi |
| docs/experiment_protocol.md, optimization_progress.md, optimization_report.md, reproduction.md | Keputusan metodologi, progres, laporan dan perintah reproduksi |

### Pengujian aktual

- Lulus pemeriksaan 500 JPEG, 20 kelas, split, hash, statistik, smoke test satu epoch dan 38 run training termasuk ulangan. Total ini terdiri dari satu smoke test, 27 kandidat dan 10 tahap pengulangan. Training berjalan berurutan pada CPU dengan enam thread intra-op. Satu epoch smoke memerlukan sekitar 2,2 detik setelah cache. Run kepala 30 epoch sekitar 8?10 detik setelah ekstraksi.
- Lulus pemeriksaan checkpoint minimum loss validasi, sembilan model lengkap yang dimuat kembali dan kesetaraan probabilitas validasi terhadap checkpoint. Akurasi, loss serta F1 uji dihitung ulang dari probabilitas. Tiga salinan baseline identik dengan arsip.
- Lulus AppTest dengan unggahan simulasi, pergantian tiga optimizer, prediksi, tampilan skor, reset hasil dan penolakan input rusak. Input kosong juga ditolak oleh fungsi praproses. Seluruh 150 kombinasi model dan gambar uji cocok dengan evaluasi. Server lokal merespons pemeriksaan kesehatan. Interaksi browser manual belum diuji.
- Training dan evaluasi awal menggunakan instalasi Python 3.10.11 yang sudah ada selama instalasi lingkungan terisolasi berlangsung. Python global tidak dimodifikasi. TensorFlow memberi peringatan retracing dan struktur input saat memanggil bagian jaringan terpisah. Pemeriksaan numerik model lengkap lulus.

- Instalasi awal mengalami timeout. Pengulangan dengan batas waktu lebih panjang berhasil di .venv310 tanpa menghapus environment lain. pip check lulus. Import Python 3.10.11, TensorFlow 2.19.0 (CPU), Keras 3.10.0, NumPy 1.26.4, Pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.7.2, Matplotlib 3.10.5, Pillow 11.2.1, Streamlit 1.52.2, JupyterLab 4.4.10, IPython 8.37.0 dan IPykernel 7.1.0 berhasil. Ketiga notebook dieksekusi di memori melalui kernel Jupyter dengan training nonaktif. Peringatan event loop Windows tidak menghentikan eksekusi.
- Audit ulang menghasilkan hash manifest identik. Pengulangan train.py memakai hasil yang selesai, jumlah run tetap 38. Pengujian demo di .venv310 pada gambar ba pertama dalam urutan test menghasilkan ba dengan skor Adam 27,77%, RMSprop 40,43% dan Nadam 37,70%. Skor ini khusus satu citra. Uji invalid lulus untuk ketiganya.
- Tidak ada run training gagal. Pencarian menyeluruh, batch alternatif, brightness, pembukaan semua lapisan dan pengambilan dataset eksternal tidak dijalankan untuk menjaga ruang pencarian terbatas dan sumber data terverifikasi.

### Menjalankan dan menyiapkan publikasi

Ikuti [reproduksi lokal](reproduction.md). Dari akar project gunakan `.\.venv310\Scripts\python.exe -m streamlit run app.py`. Untuk membaca hasil saja, jalankan notebook tanpa mengubah RUN_TRAINING.

Audit Git dengan indeks sementara memeriksa 57 kandidat file termasuk dokumentasi dan grafik, aturan pengabaian, PNG, ukuran, sintaks Python, output notebook dan tautan lokal. Dataset, bobot, manifest, cache, backup dan environment tidak ikut. Ini pemeriksaan teknis lokal, bukan verifikasi lisensi. Tinjau perubahan dan hak penggunaan kode sebelum membuat repository, memilih lisensi, melakukan commit atau push secara manual. Folder aktif belum diinisialisasi sebagai repository. Tidak ada publikasi atau deployment. Pengguna lain memerlukan akses sah ke model yang cocok untuk demo dan dataset asli untuk reproduksi penuh.
