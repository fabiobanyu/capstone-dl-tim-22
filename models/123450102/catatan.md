# Catatan Model Autoencoder (AE) - NIM 123450102

## Cara Menjalankan
python models/123450102/run.py --seed 1

## Hasil Run (seed 1)
- val_mae: 5.376626
- val_rmse: 10.184212
- val_r2: 0.984728
- durasi_detik: 29.5 (cpu laptop, n_val: 338)
- Berkas results/123450102/metrics.json dan results/123450102/pred_val.npy di-commit bersama dari eksekusi yang sama.

## Mengapa Hasil Bisa Berbeda-Beda
- Nilai metrik saat dijalankan ulang atau di lingkungan/sesi berbeda dapat bergeser (misalnya sekitar 5,377 vs 5,03 atau 5,51) karena pelatihan jaringan saraf bersifat stokastik (inisialisasi bobot, urutan pengacakan mini-batch, dan operasi komputasi antar-sesi/mesin) apabila determinisme tidak dikunci penuh.
- Selain itu, ketidaksesuaian penelusuran sebelumnya juga dipicu oleh pred_val.npy yang belum ikut ter-commit bersama metrics.json dari satu run yang sama.
