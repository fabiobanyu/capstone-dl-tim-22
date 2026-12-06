# Catatan model 123450086 — Transformer encoder atas patch

## Status

Sudah dilatih pada data primer meja (`sesi-20261117-220432`, data_hash `c70ef6fa3c33a2da1ff7d7050f56af9b`,
n_val 338). Tiga seed dan dua ablation selesai (Sprint 2, tugas #21). Hasil tiap percobaan ada di
`results/123450086/` (seed 1 di folder utama, sisanya di `seed2/`, `seed3/`, `ablasi_patch16/`, `ablasi_tanpa_posfrek/`).

Perintah ulang:

```
python models/123450086/run.py --seed 1 --ekspor-onnx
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
- 72.193 parameter, sengaja kecil karena ukuran ONNX dan latensi ikut dinilai.

## Ukuran ONNX dan latensi

Diukur dengan `--ekspor-onnx` (seed 1, opset 18, onnxruntime CPU di laptop, 1 sampel per inferensi,
10 kali pemanasan lalu rerata 100 kali). Berkas ONNX dibuat sementara dan tidak di-commit; angkanya
tersimpan di `results/123450086/onnx.json`.

| Ukuran ONNX | Latensi CPU | Selisih maks keluaran ONNX vs PyTorch |
|---|---|---|
| 336,4 KiB | 0,505 ms/sampel | 2,4e-7 (keluaran sama) |

## Alasan optimizer

AdamW (lr 1e-3, weight decay 0,01) dengan jadwal cosine dan gradient clipping 1,0.
AdamW umum dipakai untuk Transformer; weight decay terpisah dari gradien membantu regularisasi,
dan clipping menjaga pelatihan tetap stabil di awal.

## Regularisasi

Dropout 0,1 di encoder, weight decay 0,01. SpecAugment belum dipakai karena MAE validasi sudah cukup rendah (R² sekitar 0,96)
dan belum terlihat overfit berat; bisa dicoba di sprint berikutnya.

## Pencarian hyperparameter (tabel)

15 epoch, batch 32, AdamW lr 1e-3, seed 1. MAE dalam satuan PWM (0-255); % duty = MAE / 255 x 100.

| Konfigurasi | Patch | Pos. frekuensi | Parameter | MAE val (PWM) | MAE val (% duty) | RMSE val | R² val |
|---|---|---|---|---|---|---|---|
| **akhir** | 8x8 | ya | 72.193 | **6,22** | **2,44** | 16,28 | 0,961 |
| ablation 1 | 16x16 | ya | 84.097 | 7,33 | 2,87 | 22,31 | 0,927 |
| ablation 2 | 8x8 | tidak | 71.681 | 7,58 | 2,97 | 19,24 | 0,945 |

## Ablation (>= 2)

Kedua ablation baru dijalankan dengan **seed 1 saja**, jadi kesimpulannya masih awal (indikasi, belum pasti).
Pembandingnya adalah konfigurasi akhir seed 1 hasil jalan ulang 5 Des (MAE 6,22, RMSE 16,28), dengan kode yang sama.

1. **Patch 16x16 (bukan 8x8).** MAE naik dari 6,22 ke 7,33 dan RMSE dari 16,28 ke 22,31. Patch besar membuat
   jumlah token jauh lebih sedikit (64x30 hanya jadi 4x2 = 8 token, dibanding 8x4 = 32 token pada patch 8x8),
   sehingga tiap token mencampur banyak pita frekuensi sekaligus. Dugaan kami, detail letak nada kipas ikut hilang.
2. **Tanpa positional embedding frekuensi.** MAE naik dari 6,22 ke 7,58 dan RMSE dari 16,28 ke 19,24. Tanpa
   posisi frekuensi, model tidak tahu sebuah patch berasal dari pita rendah atau tinggi. Dugaan kami, informasi
   itu berguna karena letak nada berubah saat PWM berubah.

Urutan kedua ablation tidak konsisten antarmetrik: menurut MAE, tanpa posisi frekuensi sedikit lebih buruk
(7,58 vs 7,33), tetapi menurut RMSE patch 16x16 yang lebih buruk (22,31 vs 19,24). Jadi kami tidak menyimpulkan
mana yang paling merusak. Selisih MAE terhadap konfigurasi akhir hanya sekitar 1,1 dan 1,4 PWM, sedangkan
std antarseed konfigurasi akhir 0,76 PWM. Selisih ini belum jauh di atas variasi seed, jadi ablation perlu
diulang dengan seed 2 dan 3 sebelum bisa disimpulkan dengan yakin.

Kesimpulan sementara: konfigurasi akhir tetap patch 8x8 dengan positional embedding frekuensi.

## Hasil 3 seed konfigurasi akhir

| seed | MAE val (PWM) | MAE val (% duty) | RMSE val | R² val | durasi (s) |
|---|---|---|---|---|---|
| 1 | 6,22 | 2,44 | 16,28 | 0,961 | 125 |
| 2 | 6,16 | 2,41 | 18,34 | 0,950 | 123 |
| 3 | 4,87 | 1,91 | 12,55 | 0,977 | 116 |
| **rerata ± std** | **5,75 ± 0,76** | **2,26 ± 0,30** | **15,72 ± 2,94** | **0,963 ± 0,013** | |

Std memakai simpangan baku sampel (n-1). Data dan arsitektur ketiga seed sama, yang beda hanya inisialisasi
bobot dan urutan batch.

**Kenapa seed 1 dijalankan ulang?** Hasil seed 1 lama (24 Nov: MAE 4,41, 53 s) dibuat sebelum `run.py` diubah
untuk ablation (29 Nov). Perubahan itu menggeser urutan inisialisasi positional embedding (`pos_f` dipindah ke
urutan terakhir), sehingga seed 1 yang sama menghasilkan bobot awal yang berbeda. Seed 2, seed 3, dan ablation
dijalankan dengan kode baru, jadi seed 1 lama tidak sebanding. Setelah dijalankan ulang dengan kode yang sama
(5 Des), seed 1 menjadi MAE 6,22. Angka lama 4,41 tidak dipakai lagi. Pelajarannya: setiap perubahan kode,
sekecil apa pun, bisa mengubah hasil per seed, jadi semua seed harus dijalankan dengan versi kode yang sama.

## Rencana berikutnya

- Mengulang kedua ablation dengan seed 2 dan 3 agar kesimpulannya tidak bergantung pada satu seed.
- Mencoba SpecAugment ringan untuk melihat apakah variasi antarseed bisa dikurangi.
