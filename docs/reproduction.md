# Reproduksi di Windows dengan PowerShell

Gunakan Python 3.10.11 64-bit. Jalankan dari akar project. Jika environment sudah tersedia, lewati pembuatan ulang. Pilih interpreter yang sama di VS Code.

```powershell
py -3.10 -m venv .venv310
$py = ".\.venv310\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -m jupyterlab notebooks
```

Notebook menampilkan hasil publik tanpa data mentah. Untuk inferensi perlu tiga model lokal yang cocok dengan metadata, sebagaimana [panduan model](../models/README.md). Untuk mengulang pipeline perlu [dataset asli](../data/README.md), bobot ImageNet MobileNetV2 224 tanpa kepala dan ketiga arsip baseline di `results/experiments/<optimizer>/<run_id>/` berisi model dan training_history.csv. Keras dapat meminta unduhan bobot ImageNet jika belum ada di cache. Pada lingkungan baru, tempatkan juga model baseline di models/ sebelum promosi. Jangan mencampur file dari seri berbeda.

```powershell
& $py scripts/audit_dataset.py
& $py scripts/train.py
& $py scripts/select_models.py
& $py scripts/evaluate.py
& $py scripts/plots.py
& $py scripts/check_demo.py
& $py scripts/check_repo.py
& $py -m streamlit run app.py
```

Jika launcher py tidak mendeteksi Python 3.10, pilih langsung python.exe versi 3.10 melalui VS Code. Pada perangkat ini environment sudah terpasang. Cukup tetapkan variabel $py tanpa membuat ulang environment.

Untuk verifikasi tambahan jalankan perintah berikut setelah plots.py.

```powershell
& $py scripts/report.py
& $py scripts/check_results.py
& $py scripts/check_notebooks.py
```

Setelah audit tinjau near_duplicate_review.png. Setelah train.py tinjau augmentation.png. Keduanya lokal di results/audit. train.py menjalankan smoke test lalu empat kombinasi untuk ketiga optimizer secara berurutan. select_models.py mengunci pilihan dan replikasi. evaluate.py melakukan evaluasi akhir dan aktivasi lokal. plots.py menyalin tabel ringkas dan membuat grafik. check_demo.py memerlukan juga artefak lokal evaluasi.

## Melanjutkan

Ulangi perintah dari tahap yang terputus. Direktori results/optimization memakai prefiks SHA manifest. Cache NPZ adalah keluaran frozen backbone. Penunjuk JSON dari hash konfigurasi menunjuk run selesai. Run terputus tetap tersimpan dan diulangi dari awal dengan ID baru. Jangan gunakan cache lama setelah mengubah kode atau versi dependency. Gunakan salinan kerja terpisah untuk seri baru. Simpan output privat secara lokal. Hasil dapat bervariasi menurut perangkat dan versi.

Baca [protokol](experiment_protocol.md) sebelum mengubah konfigurasi. Jangan memakai test untuk memutuskan eksperimen berikutnya.