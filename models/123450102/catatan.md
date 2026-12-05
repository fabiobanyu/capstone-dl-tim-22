# Catatan Model Autoencoder (AE) - NIM 123450102

## Cara Menjalankan
python models/123450102/run.py --seed 1

## Hasil Run (seed 1)
- val_mae: 5.376626
- val_rmse: 10.184212
- val_r2: 0.984728
- durasi_detik: 29.5 (cpu laptop, n_val: 338)
- Arsip hasil seed 1: results/123450102/metrics_seed1_baseline.json dan results/123450102/pred_val_seed1_baseline.npy.

## Mengapa Hasil Bisa Berbeda-Beda
- Nilai metrik saat dijalankan ulang atau di lingkungan/sesi berbeda dapat bergeser (misalnya sekitar 5,377 vs 5,03 atau 5,51) karena pelatihan jaringan saraf bersifat stokastik (inisialisasi bobot, urutan pengacakan mini-batch, dan operasi komputasi antar-sesi/mesin) apabila determinisme tidak dikunci penuh.
- Selain itu, ketidaksesuaian penelusuran sebelumnya juga dipicu oleh pred_val.npy yang belum ikut ter-commit bersama metrics.json dari satu run yang sama.

## Hasil Eksperimen Ablation (seed 1)

### Ablation 1 – Tanpa Reconstruction Loss
- Perubahan: menghilangkan komponen reconstruction loss sehingga model hanya menggunakan PWM loss.
- val_mae: 6.356088 PWM (2.492584%)
- val_rmse: 10.684430
- val_r2: 0.983191
- MAE pompa OFF: 8.515407 PWM (3.339375%)
- MAE pompa ON: 4.196770 PWM (1.645792%)
- Berkas prediksi: results/123450102/pred_val_ablation1_seed1.npy
- Berkas metrik: results/123450102/metrics_ablation1_seed1.json

### Ablation 2 – Pengurangan Dimensi Laten
- Perubahan: mengurangi dimensi laten dari 32 menjadi 16, dengan komponen loss dan pengaturan pelatihan lainnya tetap mengikuti baseline.
- val_mae: 5.507156 PWM (2.159669%)
- val_rmse: 13.135517
- val_r2: 0.974594
- MAE pompa OFF: 5.641658 PWM (2.212415%)
- MAE pompa ON: 5.372654 PWM (2.106923%)
- Berkas prediksi: results/123450102/pred_val_ablation2_seed1.npy
- Berkas metrik: results/123450102/metrics_ablation2_seed1.json

### Perbandingan Hasil
| Konfigurasi | MAE PWM | MAE (%) |
|---|---:|---:|
| Baseline | 5.376626 | 2.108481 |
| Ablation 1 | 6.356088 | 2.492584 |
| Ablation 2 | 5.507156 | 2.159669 |

MAE berdasarkan status pompa:
| Konfigurasi | Pompa OFF (%) | Pompa ON (%) |
|---|---:|---:|
| Baseline | 1.980603 | 2.236358 |
| Ablation 1 | 3.339375 | 1.645792 |
| Ablation 2 | 2.212415 | 2.106923 |

### Kesimpulan Sementara
Baseline menghasilkan MAE keseluruhan terendah dibandingkan kedua konfigurasi ablation. Ablation 1 menunjukkan perbedaan performa antara pompa OFF dan ON, sedangkan Ablation 2 menghasilkan MAE yang lebih seimbang pada kedua status pompa. Berdasarkan hasil validasi seed 1, baseline dipertahankan sebagai kandidat konfigurasi akhir.

## Evaluasi Konfigurasi Akhir – Baseline (3 Seed)

Konfigurasi baseline dievaluasi menggunakan tiga seed, yaitu 1, 2, dan 3. Seluruh evaluasi menggunakan 338 segmen validasi.

### Hasil Setiap Seed

| Seed | MAE (PWM) | RMSE | R² | MAE (%) |
|---|---:|---:|---:|---:|
| 1 | 5.376626 | 10.184212 | 0.984728 | 2.108481 |
| 2 | 4.891985 | 12.810794 | 0.975834 | 1.918426 |
| 3 | 6.548012 | 15.705376 | 0.963680 | 2.567848 |

### Rata-rata dan Standar Deviasi

Standar deviasi dihitung menggunakan standar deviasi sampel (ddof=1).

| Metrik | Rata-rata | Standar deviasi |
|---|---:|---:|
| MAE (PWM) | 5.605541 | 0.851415 |
| MAE (%) | 2.198251 | 0.333888 |
| RMSE | 12.900127 | 2.761666 |
| R² | 0.974747 | 0.010566 |

### Evaluasi Berdasarkan Status Pompa

| Seed | Pompa OFF (%) | Pompa ON (%) |
|---|---:|---:|
| 1 | 1.980603 | 2.236358 |
| 2 | 2.511648 | 1.325203 |
| 3 | 2.746465 | 2.389231 |
| Rata-rata | 2.412905 | 1.983597 |
| Standar deviasi | 0.392363 | 0.575287 |

### Kesimpulan
Konfigurasi baseline menghasilkan rata-rata MAE sebesar 2.198251% dengan standar deviasi 0.333888% pada tiga seed. Berdasarkan status pompa, rata-rata MAE pada kondisi pompa OFF sebesar 2.412905%, sedangkan pada kondisi pompa ON sebesar 1.983597%. Konfigurasi baseline dipertahankan sebagai konfigurasi akhir karena menghasilkan MAE validasi terendah pada perbandingan awal dengan kedua konfigurasi ablation.

Berkas metrik dan prediksi validasi setiap seed disimpan secara terpisah pada folder results/123450102.

## Ekspor ONNX dan Pengukuran Latensi

Model baseline dengan konfigurasi seed 2 diekspor ke format ONNX untuk mengukur ukuran model dan latensi inferensi. Model inferensi menggunakan bagian encoder dan kepala regresi untuk menghasilkan prediksi PWM. Decoder tidak disertakan karena hanya digunakan dalam proses pelatihan untuk menghitung reconstruction loss.

### Konfigurasi Ekspor
- Berkas model: `ae_final_seed2.onnx`
- Seed: 2
- Jumlah fitur masukan: 1.920
- Format: ONNX
- Opset: 17
- Ukuran model: 1.997,79 KiB

### Hasil Pengukuran Latensi

Pengukuran dilakukan menggunakan ONNX Runtime dengan `CPUExecutionProvider` pada laptop. Pengujian menggunakan satu segmen sebagai masukan (*batch size* 1), dengan 100 iterasi pemanasan (*warm-up*) dan 1.000 iterasi pengukuran.

| Metrik | Hasil |
|---|---:|
| Jumlah pengukuran | 1.000 |
| Median latensi | 0,055800 ms |
| Rata-rata latensi | 0,057570 ms |
| Simpangan baku latensi | 0,010952 ms |

Latensi tersebut merupakan waktu inferensi model ONNX untuk satu vektor fitur log-Mel berukuran 1.920 fitur. Pengukuran tidak mencakup proses ekstraksi fitur dari audio.

### Kesimpulan

Model ONNX baseline seed 2 memiliki ukuran 1.997,79 KiB dan rata-rata latensi inferensi sebesar 0,057570 ms per segmen pada CPU laptop. Hasil ini melengkapi evaluasi ukuran model dan kecepatan inferensi, sedangkan evaluasi performa prediksi tetap mengacu pada metrik validasi dari eksperimen tiga seed.
