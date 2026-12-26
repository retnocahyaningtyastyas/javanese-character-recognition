# Hasil eksperimen

## Riwayat akademik

[CSV historis](metrics/historical_results.csv) mencatat Adam 63%, RMSprop 48% dan Nadam 46%. Jumlah gambar dan durasi berbeda sehingga grafik ini hanya mendokumentasikan riwayat.

![Historis](figures/optimization/historis.png)

## Baseline terstandar

[CSV baseline](metrics/revised_results.csv) memakai split 400/50/50, seed 42 dan maksimum 10 epoch dengan MobileNetV2 beku. Adam menghasilkan F1 tertimbang uji 54,76%, RMSprop 47,20% dan Nadam 54,04%.

![Baseline](figures/optimization/baseline.png)

## Seleksi validasi

[CSV optimasi](metrics/optimization.csv) memuat hasil validasi. Kolom accuracy, loss, precision, recall, f1 dan macro mengacu pada validasi. Setiap tahap pada grafik menampilkan kandidat tahap tersebut, bukan maksimum kumulatif. Perbandingan dengan konfigurasi identik tersedia untuk durasi dan praproses. Tahap seleksi individual menggunakan kandidat sesuai hasil optimizer masing-masing.

![Tahap](figures/optimization/tahapan.png)

## Evaluasi akhir

[CSV final](metrics/final.csv) memisahkan metrik dengan awalan train dan test dari validasi. Demo memakai seed 42. Lihat [laporan lengkap](../docs/optimization_report.md) untuk variasi antar-seed dan interpretasi serta [CSV per kelas](metrics/per_class.csv) untuk seluruh metrik.

![Final](figures/optimization/final.png)
![Kelas](figures/optimization/kelas.png)

Kurva menunjukkan fase terakhir checkpoint terpilih. RMSprop dan Nadam melanjutkan kepala 30 epoch dengan fine-tuning lima epoch. Adam memakai backbone beku dan kepala yang dilatih sepanjang 30 epoch.

### Adam

![Kurva Adam](figures/optimization/Adam_training_performance.png)
![Matriks Adam](figures/optimization/Adam_confusion_matrix.png)

### RMSprop

![Kurva RMSprop](figures/optimization/RMSprop_training_performance.png)
![Matriks RMSprop](figures/optimization/RMSprop_confusion_matrix.png)

### Nadam

![Kurva Nadam](figures/optimization/Nadam_training_performance.png)
![Matriks Nadam](figures/optimization/Nadam_confusion_matrix.png)