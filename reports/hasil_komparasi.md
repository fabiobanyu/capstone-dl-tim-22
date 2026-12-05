# Hasil komparasi (dibangkitkan run_all.py)

Data hash: `c70ef6fa3c33a2da1ff7d7050f56af9b` · 338 jendela validasi.

| NIM | Model | seed | MAE val (% duty) | MAE val (PWM) | RMSE val (PWM) | MAE uji (PWM) | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|---|
| baseline | mfcc_rf_p0 | 1 | 4.45 | 11.3530 | 28.1619 | — | 5 | cpu laptop |
| baseline | mfcc_rf_p0 | 2 | 4.63 | 11.8099 | 29.5520 | — | 5 | cpu laptop |
| baseline | mfcc_rf_p0 | 3 | 4.45 | 11.3437 | 28.7703 | — | 5 | cpu laptop |
| 123450067 | tl | 1 | 2.94 | 7.4909 | 14.7772 | — | 137 | cpu laptop |
| 123450067 | tl | 2 | 2.29 | 5.8281 | 11.8133 | — | 136 | cpu laptop |
| 123450067 | tl | 3 | 2.74 | 6.9807 | 12.7057 | — | 139 | cpu laptop |
| 123450086 | trf | 1 | 2.31 | 5.8964 | 15.3953 | — | 52 | cpu laptop |
| 123450086 | trf | 2 | 2.06 | 5.2495 | 15.8015 | — | 51 | cpu laptop |
| 123450086 | trf | 3 | 1.91 | 4.8801 | 12.3725 | — | 50 | cpu laptop |
| 123450102 | ae | 1 | 2.43 | 6.1972 | 10.9992 | — | 18 | cpu laptop |
| 123450102 | ae | 2 | 1.26 | 3.2159 | 7.8086 | — | 18 | cpu laptop |
| 123450102 | ae | 3 | 2.04 | 5.2130 | 14.6605 | — | 18 | cpu laptop |
| 123450104 | cnn | 1 | 3.52 | 8.9854 | 14.0820 | — | 22 | cpu laptop |
| 123450104 | cnn | 2 | 4.14 | 10.5565 | 17.3150 | — | 22 | cpu laptop |
| 123450104 | cnn | 3 | 3.39 | 8.6475 | 11.6765 | — | 22 | cpu laptop |

## Ringkasan validasi

| NIM | Model | Jumlah seed | Rerata MAE validasi (% duty) | Simpangan baku sampel |
|---|---|---:|---:|---:|
| baseline | mfcc_rf_p0 | 3 | 4.5107 | 0.1045 |
| 123450067 | tl | 3 | 2.6536 | 0.3341 |
| 123450086 | trf | 3 | 2.0949 | 0.2017 |
| 123450102 | ae | 3 | 1.9119 | 0.5957 |
| 123450104 | cnn | 3 | 3.6849 | 0.3995 |
