# Catatan model CNN — Fabio (123450104)

## Status

CNN memakai label dan prediksi PWM 0–255 sesuai rancangan tim. Kerangka sudah diuji pada simulasi, dan CNN telah dilatih pada rekaman asli untuk tugas #12 Sprint 1.

## Masukan dan Keluaran

- **Masukan**: Log-mel 64 pita, 1 detik (bentuk `[N, 1, 64, waktu]`, `waktu >= 4`).
- **Keluaran**: PWM kontinu 0–255. MAE dalam skala ini dikalikan 100/255 untuk dilaporkan dalam persen duty.
- **Normalisasi**: Dilakukan sekali oleh pemuat data tim berdasarkan statistik data latih; CNN tidak mengulang normalisasi.

## Arsitektur acuan Sprint 1 (P0)

1. **Feature Extractor**:
   - Conv2d(1 -> 16, kernel 3x3, pad 1) + ReLU + MaxPool2d(2)
   - Conv2d(16 -> 32, kernel 3x3, pad 1) + ReLU + MaxPool2d(2)
   - Conv2d(32 -> 64, kernel 3x3, pad 1) + ReLU
   - AdaptiveAvgPool2d((1, 1))
2. **Regressor Head**:
   - Flatten + Dropout(p=0.2)
   - Linear(64 -> 1) + Sigmoid (rasio 0–1), dikalikan 255 saat prediksi
3. **Optimizer**: Adam dengan learning rate 0.001 dan weight decay 0.0001 (L2 regularization).
4. **Fungsi Rugi**: Mean Squared Error (MSE Loss), memakai target dibagi 255 selama pelatihan. Prediksi untuk evaluator dikembalikan ke 0–255. Metrik utama: MAE dalam % duty.

## Hasil rekaman asli (seed 1)

- Sesi `sesi-20261117-220432` memakai manifest dan pemotongan audio dari PR #24. Ada 270 kondisi dengan 3.711 segmen latih dan 338 segmen validasi. Sebanyak 1.018 segmen dikunci untuk uji akhir.
- MAE validasi 20,036744 PWM atau **7,86% duty**. RMSE 27,159688 PWM dan R² 0,891384.
- Hash evaluator `c70ef6fa3c33a2da1ff7d7050f56af9b`, sama dengan baseline tim di PR #24. Pelatihan dan pemuatan data memakan 34,9 detik pada CPU laptop.
- Reproduksi dari akar repo setelah mengekstrak ZIP sesi ke lokasi pada protokol: `python models/123450104/run.py --seed 1`.

## Hasil simulasi terbaru (seed 1)

- Data: simulasi 270 kondisi dari `meja.py`, kode main `29f8fe3`, hash evaluator `a8922184f4e06b82ad3c1125e53e4506`.
- Validasi: 342 segmen; data uji tidak digunakan. Durasi pelatihan dan pemuatan: 32,6 detik pada CPU.
- CNN: MAE 6,681280 PWM = 2,6201% duty; RMSE 8,492593 PWM; R² 0,989391.
- Baseline ridge, diuji ulang pada simulasi dan split yang sama: MAE 11,287073 PWM = 4,4263% duty. Baseline ini bukan pembanding MFCC + Random Forest/SVM yang diwajibkan.
- Angka di atas hanya pengujian simulasi, belum membuktikan performa pada rekaman fisik.
- Artefak seed 1 simulasi tersimpan di `results/123450104/simulasi/`.

## Catatan hasil simulasi sebelumnya (belum terverifikasi ulang)

Catatan versi sebelumnya mencantumkan data simulasi 270 kondisi. File metrik dan data yang mendasari angka ini belum tersedia untuk diperiksa di laptop ini; hasil berikut bukan hasil model yang baru disesuaikan:
- **Jumlah sampel**: 5.130 jendela (latih: 4.617, validasi: 513)
- **Epoch**: 10
- **Durasi komputasi**: 20.5 detik (CPU laptop)
- **Metrik Validasi**:
  - MAE: **2.8642%** duty
  - RMSE: **3.2796%** duty
- **Keluaran**: Valid 1D array (`shape = (513,)`) tanpa nilai NaN/Inf.

Evaluator starter menulis `val_mae` dalam satuan yang sama dengan label (PWM 0–255). Untuk MAE persen duty, kalikan `val_mae` dengan 100/255; jangan menyunting `metrics.json` secara manual.

## Sprint 2 — ablation pada data primer

Eksperimen memakai 3.711 jendela latih dan 338 jendela validasi dari protokol tim,
dengan sidik data evaluator `c70ef6fa3c33a2da1ff7d7050f56af9b`. Semua varian dilatih
10 epoch dengan batch 32, Adam (`lr=0.001`, `weight_decay=0.0001`) dan MSE. Konfigurasi
acuan memakai dropout 0,2 dan pooling global. Tiap ablation memakai seed 1.

| Varian | Perubahan terhadap acuan | MAE (PWM) | MAE (% duty) | Kesimpulan |
|---|---|---:|---:|---|
| `p0` | Acuan dengan 64 pita | 20,065 | 7,87 | Titik pembanding untuk ablation. |
| `p1` | Pita yang menerima energi di atas 900 Hz dinolkan pada masukan P0 | 21,163 | 8,30 | MAE naik 0,43 poin persentase dari P0. |
| `tanpa-dropout` | Dropout diubah dari 0,2 menjadi 0 pada P0 | 18,709 | 7,34 | MAE turun 0,53 poin persentase dari P0. |
| `pool-frekuensi` | Pooling waktu, dengan delapan grup frekuensi untuk kepala regresi | 8,985 | 3,52 | MAE terendah pada seed 1. |
| `pool-frekuensi-p1` | Masker 900 Hz pada `pool-frekuensi` | 19,372 | 7,60 | MAE naik 4,07 poin persentase dari versi delapan grup dengan pita penuh. |

Pembatasan memakai dukungan filter mel protokol. Sebanyak 20 dari 64 pita dipertahankan.
Dimensi tensor tetap sama karena 44 pita lain diganti nol setelah standardisasi.
Referensi dB per jendela tetap dihitung oleh pemuat data dari spektrum penuh. Ini menguji
pengaruh menghilangkan pita pada masukan CNN. Selisih pada pooling frekuensi menunjukkan
informasi pita tinggi membantu model tersebut. Sumber fisik informasinya belum dipastikan.

## Konfigurasi akhir

`pool-frekuensi` mempertahankan posisi relatif pita untuk kepala regresi, dengan 23.809
parameter dan dropout 0,2. Dipilih berdasarkan MAE validasi terendah pada seed 1.

| Seed | MAE (% duty) | RMSE (PWM) | R² | Waktu (s) |
|---:|---:|---:|---:|---:|
| 1 | 3,5237 | 14,0820 | 0,9708 | 21,5 |
| 2 | 4,1398 | 17,3150 | 0,9559 | 21,8 |
| 3 | 3,3912 | 11,6765 | 0,9799 | 24,7 |
| Rerata ± simpangan baku sampel | **3,68 ± 0,40** | | | |

Metrik dan prediksi tiap run tersimpan di [hasil Sprint 2](../../results/123450104/sprint-2/).
Berkas utama [metrics.json](../../results/123450104/metrics.json) berisi konfigurasi akhir seed 3.
Pelatihan dijalankan pada CPU laptop dengan Python 3.14, PyTorch 2.14.0, `OMP_NUM_THREADS=4`
dan `OPENBLAS_NUM_THREADS=1`. Dari akar repo dengan data primer tersedia:

```bash
python models/123450104/run.py --seed 1 --varian p1
python models/123450104/run.py --seed 1 --varian tanpa-dropout
python models/123450104/run.py --seed 1 --out-dir results/123450104/sprint-2/pool-frekuensi/seed-1
python models/123450104/run.py --seed 2 --out-dir results/123450104/sprint-2/pool-frekuensi/seed-2
python models/123450104/run.py --seed 3
```

## Alasan pemilihan optimizer dan regularisasi

Adam (laju belajar 0,001, weight decay 0,0001) dipakai karena laju belajarnya adaptif per
parameter, sehingga CNN kecil ini tidak membutuhkan penjadwal laju belajar, dan 0,001 adalah
nilai awal yang lazim untuk Adam. Weight decay 0,0001 memberi regularisasi L2 ringan, dan
dropout 0,2 sebelum lapisan linear adalah regularisasi kedua.

Batasnya: pada seed 1, menghapus dropout dari pooling global justru menurunkan MAE 0,53 poin
(`tanpa-dropout`, 7,34% duty), jadi manfaat dropout belum terbukti. Dropout tetap dipakai pada
konfigurasi akhir tanpa uji `tanpa-dropout` pada delapan grup. Optimizer lain (misalnya SGD
dengan momentum atau AdamW) dan nilai laju belajar, weight decay, jumlah epoch, serta ukuran
batch lain belum dibandingkan.

## Pencarian hyperparameter dan sensitivitas jumlah grup frekuensi

Yang dicari pada Sprint 2 adalah bentuk kepala regresi, bukan parameter optimasi. Semua baris
memakai seed 1, validasi yang sama (338 jendela), dropout 0,2, dan 10 epoch. Baris `p0`
(1 grup) dan `pool-frekuensi` (8 grup) berasal dari tabel ablation di atas. Baris lain dijalankan
setelah konfigurasi akhir dibekukan, dengan `python models/123450104/cari_grup.py --grup N --seed 1`
(skrip itu tidak mengubah `run.py`).

| Jumlah grup | Varian | MAE (PWM) | MAE (% duty) | Sumber |
|---:|---|---:|---:|---|
| 1 | `p0` | 20,065 | 7,87 | `sprint-2/p0/seed-1/` |
| 2 | `grup-2` | 12,315 | 4,83 | `sprint-2/grup-2/seed-1/` |
| 4 | `grup-4` | 10,479 | 4,11 | `sprint-2/grup-4/seed-1/` |
| 8 | `pool-frekuensi` (akhir) | 8,985 | 3,52 | `sprint-2/pool-frekuensi/seed-1/` |
| 16 | `grup-16` | 5,575 | 2,19 | `sprint-2/grup-16/seed-1/` |

MAE turun terus saat grup bertambah. Arah ini sejalan dengan dugaan bahwa posisi pita membawa
informasi bagi kepala regresi, tetapi satu seed belum membuktikannya. Pada seed 1, 16 grup
(2,19%) lebih baik 1,34 poin persentase daripada konfigurasi akhir 8 grup (3,52%), selisih yang
lebih besar daripada simpangan baku antarseed konfigurasi akhir (0,40). Konfigurasi akhir
tidak diubah: laporan tetap memakai 8 grup (3,68 ± 0,40%) karena 16 grup baru dicoba pada
satu seed setelah konfigurasi akhir dibekukan dan dipilih dari validasi yang sama. Jika
16 grup dijadikan konfigurasi akhir, ia harus dijalankan pada seed 2 dan 3 lebih dulu.

Di Windows, bila keluaran `cari_grup.py` atau `run.py` dialihkan ke berkas atau pipa, evaluator
tim berhenti dengan `UnicodeEncodeError` saat mencetak tanda panah, setelah `metrics.json`
selesai ditulis. Set `PYTHONUTF8=1` untuk menghindarinya.

## Galat per duty dan pemeriksaan kondisi 34

MAE berikut dihitung pada validasi dengan merata-ratakan tiga seed. Puncak berupa frekuensi
dengan daya Welch tertinggi di atas 0 Hz untuk masing-masing kondisi validasi setelah
detik pertama dibuang (audio 16 kHz, segmen Welch 4.096 titik).

| PWM | Jendela validasi | MAE (% duty) | Puncak (Hz), pompa 0 / 200 |
|---:|---:|---:|---:|
| 0 | 38 | 2,48 | 7,8 / 1.000 |
| 32 | 38 | 3,31 | 5.000 / 5.000 |
| 64 | 37 | 5,23 | 2.000 / 2.000 |
| 96 | 38 | 8,01 | 2.000 / 2.000 |
| 128 | 37 | 2,27 | 1.000 / 1.000 |
| 160 | 38 | 3,65 | 1.000 / 1.000 |
| 192 | 38 | 2,71 | 1.773,4 / 1.000 |
| 224 | 37 | 2,24 | 2.125 / 1.765,6 |
| 255 | 37 | 3,21 | 35,2 / 31,2 |

Kondisi 34 (ulangan 4, PWM 96, pompa 0) tetap berada di latih. Puncak dayanya 2.000 Hz
dan 87,82% daya berada di atas 900 Hz. Kondisi 15 dengan duty dan pompa yang sama pada
ulangan validasi memiliki puncak yang sama, dengan 51,95% daya di atas 900 Hz. Ini
memperlihatkan perbedaan komposisi spektral antarulangan. PWM 96 punya MAE validasi terbesar
dalam tabel, dihitung dari kondisi 15 dan 229, bukan kondisi 34.

Catatan: `PROTOKOL.md` dan `data/CATATAN-SESI.md` (PR #33) menulis 88,01% daya di atas
900 Hz untuk kondisi 34, sedangkan angka di atas 87,82%. Kedua angka belum direkonsiliasi
(kemungkinan beda pengaturan jendela Welch); tidak ada kesimpulan di sini yang bergantung
pada selisih 0,19 poin persentase itu.

## Ukuran model dan latensi CPU (Sprint 2)

Diukur dengan `python models/123450104/ukur_onnx.py` (perlu `pip install onnx onnxruntime`),
pada konfigurasi akhir `pool-frekuensi`.

| Besaran | Nilai |
|---|---|
| Parameter | 23.809 |
| Ukuran berkas ONNX | 95,3 KiB |
| Latensi satu sampel (batch 1, ONNX Runtime CPU) | median 0,058 ms; 0,058–0,061 ms pada lima ulangan 100 iterasi |
| Selisih maksimum keluaran PyTorch vs ONNX | 0 (satu masukan acak) |

Cara ukur disamakan dengan `models/123450067/catatan.md`: ekspor ONNX opset 18, 10
pemanasan, rata-rata 100 inferensi. Bandingkan dengan TL `pool-frekuensi`: 4.496,7 KiB dan
1,20 ms/sampel (1.148.458 parameter), sehingga CNN sekitar 47 kali lebih kecil dan sekitar 21 kali
lebih cepat per sampel.

Batas angka ini:

- Bobot belum dilatih. Ukuran dan latensi tidak bergantung pada nilai bobot, tetapi berkas ONNX
  hasil pelatihan belum dibuat dan belum diperiksa kembali MAE-nya setelah ekspor.
- Satu laptop (CPU AMD64 Family 25 Model 33, 6 thread torch, Python 3.14.7, PyTorch 2.14.0,
  onnxruntime 1.29.0). Laptop yang dipakai Qois untuk angka TL belum tercatat, jadi rasio
  latensi hanya indikatif. Latensi di laptop meja belum diukur.
- Waktu ekstraksi log-mel dan pembacaan audio tidak ikut terhitung.
