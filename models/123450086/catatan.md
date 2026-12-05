# Catatan model 123450086 — Transformer encoder atas patch

## Status

Sudah dilatih pada data primer meja (`sesi-20261117-220432`, data_hash `c70ef6fa3c33a2da1ff7d7050f56af9b`,
n_val 338). Tiga seed dan dua ablation selesai (Sprint 2, tugas #21). Hasil tiap percobaan ada di
`results/123450086/` (seed 1 di folder utama, sisanya di `seed2/`, `seed3/`, `ablasi_patch16/`, `ablasi_tanpa_posfrek/`).

Perintah ulang:

```
python models/123450086/run.py --seed 1
python models/123450086/run.py --seed 2 --label seed2
python models/123450086/run.py --seed 3 --label seed3
python models/123450086/run.py --seed 1 --patch 16x16 --label ablasi_patch16
python models/123450086/run.py --seed 1 --tanpa-pos-frek --label ablasi_tanpa_posfrek
```

## Arsitektur (konfigurasi akhir)

- Masukan: log-mel 64 pita, 1 detik, bentuk `[N, 64, waktu]` atau `[N, 1, 64, waktu]`.
- Normalisasi fitur (z-score per pita dari data latih) dilakukan di `src/protokol/data.py`, tidak diulang di `run.py`.
- Label: taraf PWM 0-255 sesuai PROTOKOL.md tim.
- Patch 8 x 8 (pita x frame) -> patch embedding (Conv2d kernel = stride = ukuran patch) ke d_model 64.
- Token [CLS] + positional embedding terpisah untuk sumbu frekuensi dan waktu.
- Transformer encoder 2 lapis, 4 head, feed-forward 128, dropout 0.1, pre-norm.
- Kepala regresi: LayerNorm + Linear dari token [CLS] -> 1 angka duty.
- Target distandarkan (mean/std data latih), prediksi dikembalikan ke satuan semula lalu dipotong ke rentang label latih.
- 72.193 parameter (perkiraan ~0,3 MB float32), sengaja kecil karena ukuran ONNX dan latensi ikut dinilai.

## Alasan optimizer

AdamW (lr 1e-3, weight decay 0,01) dengan jadwal cosine dan gradient clipping 1,0.
AdamW umum dipakai untuk Transformer; weight decay terpisah dari gradien membantu regularisasi,
dan clipping menjaga pelatihan tetap stabil di awal.

## Regularisasi

Dropout 0,1 di encoder, weight decay 0,01. SpecAugment belum dipakai karena MAE validasi sudah rendah (R² 0,97)
dan belum terlihat overfit berat; bisa dicoba di sprint berikutnya.

## Pencarian hyperparameter (tabel)

15 epoch, batch 32, AdamW lr 1e-3, seed 1. MAE dalam satuan PWM (0-255); % duty = MAE / 255 x 100.

| Konfigurasi | Patch | Pos. frekuensi | Parameter | MAE val (PWM) | MAE val (% duty) | RMSE val | R² val |
|---|---|---|---|---|---|---|---|
| **akhir** | 8x8 | ya | 72.193 | **4,41** | **1,73** | 13,35 | 0,974 |
| ablation 1 | 16x16 | ya | 84.097 | 7,33 | 2,87 | 22,31 | 0,927 |
| ablation 2 | 8x8 | tidak | 71.681 | 7,58 | 2,97 | 19,24 | 0,945 |

## Ablation (>= 2)

1. **Patch 16x16 (bukan 8x8).** MAE naik dari 4,41 ke 7,33. Patch besar membuat jumlah token jauh lebih sedikit
   (64x30 hanya jadi 4x2 = 8 token, dibanding 8x4 = 32 token pada patch 8x8), jadi tiap token mencampur banyak pita frekuensi sekaligus. Padahal perbedaan
   kecepatan kipas terlihat dari letak nada (frekuensi) yang bergeser sedikit, sehingga detail itu hilang.
   Parameternya malah lebih banyak (proyeksi patch lebih besar) tapi hasilnya lebih buruk.
2. **Tanpa positional embedding frekuensi.** MAE naik dari 4,41 ke 7,58. Tanpa informasi posisi frekuensi,
   model tidak tahu sebuah patch berasal dari pita rendah atau tinggi, padahal justru letak nada itulah yang
   berubah saat PWM berubah. Ini ablation yang paling merusak, jadi posisi frekuensi memang penting.

Kesimpulan: konfigurasi akhir tetap patch 8x8 dengan positional embedding frekuensi.

## Hasil 3 seed konfigurasi akhir

| seed | MAE val (PWM) | MAE val (% duty) | RMSE val | R² val | durasi (s) |
|---|---|---|---|---|---|
| 1 | 4,41 | 1,73 | 13,35 | 0,974 | 53 |
| 2 | 6,16 | 2,41 | 18,34 | 0,950 | 123 |
| 3 | 4,87 | 1,91 | 12,55 | 0,977 | 116 |
| **rerata ± std** | **5,15 ± 0,91** | **2,02 ± 0,36** | **14,75 ± 3,14** | **0,967 ± 0,014** | |

Seed 2 paling buruk: data dan arsitektur sama, yang beda hanya inisialisasi bobot dan urutan batch.
Selisih antarseed (sekitar 1,7 PWM) lebih kecil daripada selisih karena ablation (3 PWM ke atas),
jadi kesimpulan ablation di atas tidak sekadar kebetulan seed. Durasi seed 1 lebih singkat karena
dijalankan di sesi berbeda (bukan karena modelnya beda).

## Rencana berikutnya

- Ekspor ONNX dan ukur ukuran (KB) serta latensi (ms) untuk purwarupa.
- Mencoba SpecAugment ringan untuk melihat apakah variasi antarseed bisa dikurangi.
