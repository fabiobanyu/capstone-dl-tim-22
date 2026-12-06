# Catatan model 123450067

## Alasan optimizer

Model memakai **AdamW** dengan laju pembelajaran bertingkat (*discriminative learning rates*): `1e-3` pada lapisan adaptor (`Conv2d(1 -> 3)` + `BatchNorm2d`) dan kepala regresi, serta `5e-4` pada *backbone* `MobileNetV3-Small` saat tahap *fine-tuning*, dipadukan dengan penjadwalan `CosineAnnealingLR`.

1. **Decoupled Weight Decay (`1e-4`):** AdamW memisahkan penalti peluruhan bobot dari pembaruan momentum adaptif sehingga bobot pralatih ImageNet tidak cepat rusak saat menyesuaikan diri ke domain spektrogram suara kipas.
2. **Pelatihan dua tahap:** 2 *epoch* pertama hanya melatih adaptor dan kepala regresi (*backbone* dibekukan, `features.eval()` agar statistik BatchNorm pralatih tidak bergeser), lalu dilanjutkan 8 *epoch* *fine-tuning* penuh.

## Regularisasi

- **Dropout (`0.2`):** Diletakkan sebelum lapisan keluaran regresi (`Linear(128, 1)`) agar kepala regresi tidak bergantung pada fitur laten tunggal.
- **Weight Decay (`1e-4`):** Diterapkan lewat AdamW pada seluruh parameter model.
- **Gradient Clipping (`max_norm=1.0`):** Menjaga kestabilan pembaruan gradien selama fase *fine-tuning*.
- **Standardisasi target sementara:** Target PWM `0.0` s.d. `255.0` distandarkan memakai `mean` dan `std` data latih selama perhitungan *loss* MSE, lalu dikembalikan ke skala PWM dan dibatasi ke `[0.0, 255.0]` saat inferensi.

## Pencarian hyperparameter (data simulasi)

Seluruh uji coba di bawah ini dijalankan pada data simulasi 270 kondisi (`data_hash: a8922184f4e06b82ad3c1125e53e4506`, `n_train=3762`, `n_val=342`, `batch_size=32`, CPU laptop). Tabel ini disimpan sebagai arsip pencarian konfigurasi awal sebelum data rekaman fisik meja uji tersedia; hasil pelatihan pada data primer dicatat pada bagian akhir dokumen ini.

| ID | Backbone & Input | Strategi Pembekuan | Epoch | LR (Head / Backbone) | Val MAE (PWM / % duty) | Val RMSE | Val R² | Durasi (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SIM-01 | MobileNetV3-Small (`64x30`) | Frozen penuh | 10 | `1e-3` / - | `32.9950` (`12.94%`) | `43.9424` | `0.71597` | `51.3` |
| SIM-02 | MobileNetV3-Small (`64x30`) | Unfreeze 3 blok akhir | 10 | `1e-3` / `1e-4` | `22.5021` (`8.82%`) | `30.8713` | `0.85981` | `83.7` |
| SIM-03 | MobileNetV3-Small (`64x30`) | Unfreeze penuh | 10 | `1e-3` / `1e-4` | `13.0413` (`5.11%`) | `17.7658` | `0.95357` | `147.4` |
| SIM-04 | MobileNetV3-Small (`96x96`) | Unfreeze 3 blok akhir | 10 | `1e-3` / `1e-4` | `11.0899` (`4.35%`) | `15.2473` | `0.96580` | `104.5` |
| SIM-05 | MobileNetV3-Small (`96x96`) | Unfreeze penuh | 12 | `1e-3` / `5e-4` | `2.7454` (`1.08%`) | `3.9694` | `0.99768` | `289.2` |
| **SIM-06** | **MobileNetV3-Small (`96x96` + Adaptor `1->3`)** | **Warmup 2 + Fine-tune 8** | **10** | **`1e-3` / `5e-4`** | **`1.9434` (`0.76%`)** | **`2.8087`** | **`0.99884`** | **`251.9`** |

## Ablation (>= 2)

1. **Ablasi 1: Derajat *unfreezing* pada *backbone* pralatih (`SIM-01` vs `SIM-02` vs `SIM-03` pada input `64x30`)**
   - Membuka gradien seluruh *backbone* menurunkan `val_mae` dari `32.9950` (beku penuh) dan `22.5021` (3 blok akhir) menjadi `13.0413`. Fitur citra ImageNet perlu adaptasi bobot agar peka terhadap pola harmonik spektrogram suara kipas.
2. **Ablasi 2: Resolusi masukan & adaptor kanal (`SIM-02` vs `SIM-04`, serta `SIM-05` vs `SIM-06`)**
   - *MobileNetV3-Small* memiliki total *stride* 32 sehingga input `64x30` tereduksi menjadi `2x1` sebelum *pooling*. Mengubah ukuran spasial ke `(96, 96)` menurunkan `val_mae` parsial dari `22.5021` menjadi `11.0899`.
   - Penambahan adaptor `Conv2d(1, 3) + BatchNorm2d` beserta 2 *epoch* *warmup* sebelum *fine-tuning* menurunkan `val_mae` lebih lanjut menjadi `1.9434` (`0.76%` *duty*) dalam waktu 251.9 detik.

## Hasil pada data primer meja (`sesi-20261117-220432`)

Semua percobaan Sprint 1 dan Sprint 2 memakai dataset primer yang dibekukan (`data_hash: c70ef6fa3c33a2da1ff7d7050f56af9b`, `n_train=3711`, `n_val=338`, `ulangan=[7]`, `n_test=0`, `--final` belum dijalankan). Ringkasan hasil per perbandingan:
- Baseline non-DL (`baseline` MFCC + Random Forest, `seed 1`): `val_mae = 11.353027` (`4.45%` *duty*), `val_rmse = 28.161919`, `val_r2 = 0.88322`.
- Arsip uji simulasi (`seed 1`, `data_hash: a8922184f4e06b82ad3c1125e53e4506`, `n_val=342`): `val_mae = 1.943447` (`0.76%` *duty*), `val_rmse = 2.808664`, `val_r2 = 0.99884`.

### Sprint 2: *Ablation* komponen TL (`seed 1`)

Pemangkasan pita `> 900 Hz` (`p1` dan `pool-frekuensi-p1`) diimplementasikan di `models/123450067/run.py` dengan menolkan `44` dari `64` pita mel sebelum normalisasi/pelatihan (menyisakan `20` pita di bawah `900 Hz`, dengan frekuensi pusat batas bawah filter mel `> 900 Hz`). Semua varian dilatih pada `seed 1` menggunakan data dan urutan bobot yang identik (`results/123450067/sprint-2/<varian>/seed-1/metrics.json`).

| Varian | Konfigurasi Utama | Parameter | Val MAE (PWM) | Val MAE (% duty) | Val RMSE | Val R² | Durasi (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `p0` (Sprint 1 baseline TL) | 64 pita mel penuh, *global avg pool* (`grup_f=1`), dropout `0.2` | `1,001,002` | `8.536732` | `3.35%` | `16.803044` | `0.958426` | `223.0` |
| `p1` (tanpa pita `> 900 Hz`) | Nolkan 44/64 pita `> 900 Hz`, `grup_f=1`, dropout `0.2` | `1,001,002` | `17.375963` | `6.81%` | `29.949172` | `0.867927` | `198.2` |
| `tanpa-dropout` | 64 pita mel penuh, `grup_f=1`, dropout `0.0` | `1,001,002` | `6.979662` | `2.74%` | `16.049435` | `0.962072` | `208.4` |
| `pool-frekuensi` (terpilih) | 64 pita mel penuh, *adaptive pool* frekuensi `grup_f=3`, dropout `0.2` | `1,148,458` | `7.325363` | `2.87%` | `15.249476` | `0.965758` | `216.3` |
| `pool-frekuensi-p1` | Nolkan 44/64 pita `> 900 Hz`, `grup_f=3`, dropout `0.2` | `1,148,458` | `16.375039` | `6.42%` | `27.117495` | `0.891721` | `206.0` |

Kesimpulan *ablation*:
- **P0 vs P1 (pita `> 900 Hz`, utama):** Membuang energi di atas 900 Hz menaikkan MAE validasi lebih dari dua kali lipat (`3.35%` ke `6.81%` pada `p0 -> p1`, dan `2.87%` ke `6.42%` pada `pool-frekuensi -> pool-frekuensi-p1`), membuktikan bahwa model pralatih MobileNetV3-Small mengandalkan harmonik frekuensi tinggi dengung switching PWM alih-alih semata bunyi aliran udara rendah.
- **Arsitektur *pooling* frekuensi & regularisasi (`pool-frekuensi` vs `p0` dan `tanpa-dropout`):** Mempertahankan 3 pita frekuensi sebelum *classifier* (`grup_f=3`) dengan `Dropout(0.2)` menurunkan RMSE terbaik ke `15.249476` (R² naik ke `0.965758`) dibandingkan *global average pooling* (`16.803044`) tanpa melepas regularisasi dropout.

### Sprint 2: Konfigurasi akhir 3 seed (`pool-frekuensi`) dan ONNX

Konfigurasi akhir `pool-frekuensi` (`MobileNetV3-Small`, `1,148,458` parameter, input interpolasi `96x96`, `grup_f=3`, `Dropout(0.2)`, `weight_decay=1e-4`, 2 *epoch warmup* + 8 *epoch fine-tuning*) dijalankan pada `--seed 1`, `--seed 2`, dan `--seed 3`. Berkas `results/123450067/metrics.json` dan `results/123450067/pred_val.npy` berisi luaran `--seed 3`, sedangkan arsip tiap seed tersimpan di `results/123450067/sprint-2/pool-frekuensi/seed-{1,2,3}/`.

| Random Seed | Val MAE (PWM) | Val MAE (% duty) | Val RMSE | Val R² | Durasi (s) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Seed 1 | `7.325363` | `2.87%` | `15.249476` | `0.965758` | `216.3` |
| Seed 2 | `6.317911` | `2.48%` | `13.454312` | `0.973346` | `198.6` |
| Seed 3 (`results/123450067/metrics.json`) | `7.719860` | `3.03%` | `15.129820` | `0.966294` | `192.0` |
| **Rata-rata ± Std sampel (`ddof=1`)** | **`7.121045 ± 0.722962`** | **`2.79% ± 0.28%`** | **`14.611203 ± 1.003681`** | **`0.968466 ± 0.004235`** | **`202.30 ± 12.57`** |

Pengukuran ekspor ONNX (dijalankan ke berkas sementara, tidak ikut di-commit) melalui `onnxruntime` CPU (`100` iterasi inferensi batch 1 setelah `10` *warmup*):
- Varian `pool-frekuensi` (`1,148,458` parameter): ukuran ONNX `4496.7 KiB` (`~4.39 MiB`), latensi CPU `1.20 ms/sampel`.
- Sebagai pembanding ukuran `p0` (`1,001,002` parameter): ukuran ONNX `3920.7 KiB`, latensi CPU `1.02 ms/sampel`.
- Catatan pemilihan B-min tim: walaupun `pool-frekuensi` unggul atas `baseline` MFCC+RF (`4.45%`) dan lebih baik dari CNN `seed 3` (`3.39%`), bobot ONNX `4496.7 KiB` masih jauh lebih berat dibandingkan model *from-scratch* ringan sehingga TL wajar dipangkas bila target B-min mengutamakan ukuran ringkas.

### Diagnostik galat per taraf duty dan kondisi PWM 96 (Kondisi 34 dan 15)

Tabel galat rata-rata 3 seed `pool-frekuensi` (dan perbandingan `p0`/`p1` pada `seed 1`) di seluruh `338` segmen validasi (`ulangan=7`, 2 kondisi per taraf PWM):

| Taraf PWM (% duty) | Nomor Kondisi Val | Jumlah Segmen | MAE 3-Seed `pool-frekuensi` | MAE `p0` (Seed 1) | MAE `p1` (Seed 1) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0` (`0.0%`) | `11, 76` | `38` | `1.270` (`0.50%`) | `0.64%` | `2.67%` |
| `32` (`12.5%`) | `122, 215` | `38` | `4.629` (`1.82%`) | `4.90%` | `9.17%` |
| `64` (`25.1%`) | `72, 93` | `37` | `6.106` (`2.39%`) | `2.72%` | `8.04%` |
| `96` (`37.6%`) | `15, 229` | `38` | `27.441` (`10.76%`) | `11.43%` | `20.94%` |
| `128` (`50.2%`) | `149, 249` | `37` | `2.788` (`1.09%`) | `1.22%` | `4.45%` |
| `160` (`62.7%`) | `23, 43` | `38` | `8.097` (`3.18%`) | `3.83%` | `4.83%` |
| `192` (`75.3%`) | `234, 263` | `38` | `3.818` (`1.50%`) | `1.31%` | `2.43%` |
| `224` (`87.8%`) | `137, 231` | `37` | `4.710` (`1.85%`) | `1.97%` | `3.34%` |
| `255` (`100.0%`) | `10, 183` | `37` | `4.971` (`1.95%`) | `1.96%` | `5.31%` |

Temuan diagnostik kondisi PWM `96`:
- **Kondisi 34 (`no=34`, `ulangan=4`, `kipas=96`, `pompa=0`):** tetap dipertahankan di data latih sesuai protokol (`tidak dibuang`). Pada analisis Welch kondisi ini memiliki puncak frekuensi `2000.0 Hz`, porsi energi `> 900 Hz` sebesar `87.82%`, dan RMS `0.00792` (lihat pula [data/CATATAN-SESI.md](../../data/CATATAN-SESI.md)).
- **Kondisi 15 (`no=15`, `ulangan=7`, `kipas=96`, `pompa=0`, 19 segmen validasi):** merupakan sumber galat terbesar tunggal di set validasi bagi seluruh model tim. Pada Welch, kondisi 15 juga berpuncak di `2000.0 Hz`, tetapi energinya lebih lemah (`RMS = 0.00408`, porsi `> 900 Hz = 51.95%`) dibanding kondisi PWM 96 `pompa=200` (`no=229`, `RMS = 0.01608`, `> 900 Hz = 72.54%`). Rata-rata prediksi `pool-frekuensi` 3 seed pada kondisi 15 jatuh ke `47.20` PWM (`MAE = 48.80` PWM / `19.14%` duty), sedangkan `no=229` hanya `MAE = 6.08` PWM (`2.39%` duty). Pola ini konsisten di seluruh jalur tim (`pred_val.npy`: `baseline` `19.64%`, `123450067` seed 3 `19.69%`, `123450102` AE `10.20%`, `123450104` CNN `9.36%`, `123450086` Transformer `7.34%`), sementara pada `319` segmen selain kondisi 15 MAE `123450067` seed 3 hanya `5.19` PWM (`2.03%` duty).
