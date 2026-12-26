# Audit dataset

Semua 500 JPEG RGB terdekode. Setiap kelas memiliki 25 gambar, 20 untuk latih dan 2 atau 3 masing-masing untuk validasi dan uji. Tidak ada label folder di luar kamus, hash file berulang, atau hash piksel berulang. Pemeriksaan ini tidak mengesahkan kebenaran tulisan secara linguistik.

Ada 34 ukuran. Rasio lebar terhadap tinggi 1,313–1,457. Pada grayscale 32 × 32, median tepi atas dan bawah per gambar berkisar 142–237, rerata intensitas 133,5–232,6 dan simpangan baku 12,4–35,5. Variasi kontras dan kemungkinan distorsi resize mendasari uji augmentasi dan padding.

Hash perseptual memakai 8 × 8 koefisien awal DCT dengan ambang median. Dari 124.750 pasangan, 26 berjarak Hamming ≤4. Sepuluh melintasi split termasuk empat sekelas (ga, nya dan dua pasang ra). Peninjauan lembar lokal menunjukkan perbedaan lekukan, ujung dan ketebalan goresan. Tidak cukup bukti untuk menyatakan sumber identik atau mengubah split. Identitas penulis tidak tersedia. Kemiripan penulis antarsplit tetap mungkin. Audit seluruh label oleh ahli serta evaluasi lintas penulis masih diperlukan.

Manifest SHA-256 `7e5d24fb476e20a8184818afc153e601c17cf85b69021f82c0ca4dbc13ab7eac`. Artefak privat ada di `results/audit/`. Urutan path terurut sebelum split. CSV memuat jalur relatif, kelas, indeks, ukuran, format, statistik intensitas, tiga hash dan split. Script menolak perubahan manifest yang sudah ada.