# Tim 22 — Estimasi duty PWM kipas dari suara

Capstone Deep Learning, Program Studi Sains Data ITERA.

**Pertanyaan kasus.** Seberapa akurat duty PWM kipas bisa diperkirakan dari rekaman audio satu detik?
Kami membandingkan CNN, Transfer Learning, Transformer, Autoencoder, dan Random Forest berbasis MFCC.
Label eksperimen adalah duty PWM yang diperintahkan ke kipas. Bukti untuk kondisi di luar sesi
rekaman, termasuk ketika putaran melambat pada duty tetap, masih terbatas.

## Data dan evaluasi

Sesi primer `sesi-20261117-220432` berisi 270 kondisi dari 9 taraf duty, 2 status pompa, dan
15 ulangan. Protokol menghasilkan jendela audio 1 detik setelah detik pertama tiap kondisi dibuang.
Latih dan validasi dipisah berdasarkan ulangan, dengan 3.711 jendela latih dan 338 jendela validasi.
Tiga ulangan uji dikunci. Metrik utama adalah galat absolut rata-rata (MAE) dalam persen duty.

Lihat [protokol evaluasi](src/protokol/PROTOKOL.md), [catatan sesi](data/CATATAN-SESI.md),
[laporan tim](reports/tim.md), [log penggunaan AI](AI_LOG.md), dan
[sampul portofolio](reports/sampul-portofolio.png).

## Hasil Sprint 2

| Jalur | MAE validasi (% duty), rerata ± simpangan baku dari tiga seed |
|---|---:|
| Autoencoder | 2,20 ± 0,33 |
| Transformer | 2,26 ± 0,30 |
| Transfer Learning | 2,79 ± 0,28 |
| CNN | 3,68 ± 0,40 |
| MFCC + Random Forest (P0) | 4,51 ± 0,10 |

Seluruh metode memakai 338 jendela validasi yang sama. Pada CNN seed 1, membuang pita di
atas 900 Hz menaikkan MAE dari 3,52% ke 7,60% duty. Hasil ini menunjukkan bahwa pita tinggi
membantu prediksi. Sumber fisik sinyal dan kinerja pada kondisi putaran lambat di duty tetap
masih perlu diverifikasi. Lihat [laporan tim](reports/tim.md) untuk rincian ablation, galat
menurut status pompa, dan pertimbangan pemilihan purwarupa.

## Cara menjalankan ulang

1. Klon repo dan buka terminal di akarnya. Gunakan lingkungan Python tersendiri.

   ```bash
   git clone https://github.com/fabiobanyu/capstone-dl-tim-22.git
   cd capstone-dl-tim-22
   python -m venv .venv
   ```

2. Aktifkan lingkungan dengan `./.venv/Scripts/Activate.ps1` di PowerShell atau
   `source .venv/bin/activate` di Bash. Lalu pasang dependensi.

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Ambil arsip sesi dari [Data meja di Workbench](https://sd.itera.ac.id/workbench/meja-5volt#data-meja). Ekstrak ke folder
   `data/sesi-20261117-220432/` sehingga `label.csv`, `audio_index.csv`, dan `audio/`
   berada langsung di dalamnya. Daftar berkasnya ada di [manifest](data/MANIFEST.json).
4. Jalankan pemeriksaan sesi dan pelatihan. Jalur Transfer Learning mengunduh bobot awal
   MobileNetV3-Small pada pemakaian pertama jika belum tersimpan.

   ```bash
   python periksa_sesi.py --dir data
   python -m pytest -q
   python run_all.py --seeds 1 2 3
   ```

   Perintah terakhir menjalankan pembanding MFCC + Random Forest P0 untuk seed pertama (`--seed 1`),
   lalu melatih keempat model DL masing-masing tiga seed (total 13 pelatihan) dan menulis
   tabel per seed ke [hasil komparasi](reports/hasil_komparasi.md). Untuk mengulang Random Forest P0
   pada seed 2 dan 3 secara terpisah, jalankan `python -m src.baseline_mfcc --seed 2` dan
   `python -m src.baseline_mfcc --seed 3`. Berkas hasil utama tiap anggota di `results/` ikut
   diperbarui secara lokal saat perintah dijalankan (jangan di-*commit* bila hanya menguji ulang).
   CNN bisa dijalankan terpisah dengan `python models/123450104/run.py --seed 1`.

Lingkungan uji tim di JARVIS menggunakan Python 3.14.7, PyTorch 2.14.0+cu126
dengan eksekusi CPU, torchvision 0.28.0, NumPy 2.5.2, SciPy 1.18.0, pandas 3.0.5,
scikit-learn 1.9.0, dan joblib 1.5.3. Pengaturan uji adalah `OMP_NUM_THREADS=4`
dan `OPENBLAS_NUM_THREADS=1`.

## Anggota

| Anggota | NIM | Jalur | Peran |
|---|---|---|---|
| Fabio Banyu Cyto | 123450104 | CNN | Koordinator |
| Qois Olifio | 123450067 | Transfer Learning | Penjaga Data & Evaluasi |
| Sania Dwi Ayu Lestari | 123450086 | Transformer | Integrator |
| Rahmah Gustriana Deka | 123450102 | Autoencoder dan pembanding non-DL | Analis Utama |

## Struktur

```text
src/common/        milik starter — jangan diubah: evaluate (penilai), split (split beku), manifest (data_hash), baseline
src/protokol/      milik tim, DIBEKUKAN setelah Sprint 0 dengan persetujuan pembimbing: data.py (pemuat kasus tim), PROTOKOL.md
data/              dataset kasus tim (tidak di-commit; lihat data/MANIFEST.json)
models/<nim>/      milik satu anggota — kode model, run.py
results/<nim>/     berkas hasil anggota: pred_val.npy, pred_test.npy, metrics.json
reports/individu/<nim>.md   laporan perorangan (≤ 1200 kata)
reports/tim.md     laporan tim (6 bagian)
AI_LOG.md          catatan pemakaian AI tim
run_all.py         satu perintah: jalankan semua model dan rakit tabel komparasi
```

## Sprint 0: membekukan protokol tim

Penjaga Data \& Evaluasi mengerjakan ini bersama tim, lalu meminta persetujuan pembimbing
lewat *pull request* ke `main`:

1. Unduh dataset dari tautan di kartu *Kasus tim* ke `data/` (folder ini tidak di-commit).
   Isi `data/MANIFEST.json` dengan tautan sumber dan daftar berkas; `src.common.manifest`
   menghitung `data_hash` dari isi berkas itu, sehingga semua anggota memakai data yang sama.
2. Isi `src/protokol/data.py`: fungsi `muat()` mengembalikan `X_train, y_train, X_val, y_val,
   X_test, y_test` memakai split beku dari `src.common.split` (seed 2026). Contoh lengkap
   untuk Fashion-MNIST ada di `src/protokol/contoh_fashion_mnist.py`.
3. Tulis `src/protokol/PROTOKOL.md`: jenis tugas (`klasifikasi` atau `regresi`), metrik utama,
   ukuran split, anggaran komputasi, dan aturan evaluasi data uji (sekali, di sprint terakhir).
4. Jalankan baseline untuk memastikan jalur evaluasi hidup:

   ```bash
   pip install -r requirements.txt
   python -m src.common.baseline --seed 2026
   ```

   Hasilnya di `results/baseline/metrics.json`: batas bawah yang harus dilampaui setiap model.

   Sejak Sprint 1, Tim 22 memakai jalur itu untuk pembanding MFCC. Jika menjalankan pemeriksaan
   ridge starter lagi, jalankan ulang pembanding Tim 22 untuk memulihkan hasil yang dipakai tim.

Setelah *pull request* protokol digabung, `src/protokol/` tidak diubah lagi sampai akhir;
perubahan hanya lewat *pull request* yang disetujui pembimbing.

## Sprint 1 dan seterusnya: model tiap anggota

1. Salin `models/TEMPLATE/` menjadi `models/<nim>/`, isi `run.py` sesuai `models/README.md`.
2. Jalankan tiga seed pada konfigurasi akhir:

   ```bash
   python models/<nim>/run.py --seed 1 && python models/<nim>/run.py --seed 2 && python models/<nim>/run.py --seed 3
   ```

   Setiap run menulis `results/<nim>/metrics.json` lewat `src.common.evaluate`; Local Runner
   memeriksanya (skema `metrik/seed/data_hash`, isi sama dengan HEAD) saat *Periksa artefak*
   ditekan di aplikasi DSWorkbench.
3. Reproduksi demo Sprint 1 dari akar repo, dengan data primer di folder yang tercantum dalam
   manifes tim:

   ```bash
   pip install -r requirements.txt
   python run_all.py --seeds 1
   ```

   Perintah itu melatih pembanding MFCC + Random Forest dan keempat jalur pada pembagian ulangan
   yang sama. Tabel validasi ditulis ke `reports/hasil_komparasi.md` dan MAE dilaporkan dalam
   persen duty dengan membagi MAE PWM dengan 255 lalu dikali 100. Untuk menjalankan pembanding
   saja, gunakan `python -m src.baseline_mfcc --seed 1`.

## Yang dibakukan untuk semua tim

- Split latih/validasi beku dari data latih dengan seed 2026 (`src/common/split.py`); data uji
  hanya dievaluasi **sekali** oleh Penjaga Data pada sprint terakhir (`--final`).
- Metrik: klasifikasi → akurasi dan macro-F1; regresi → RMSE, MAE, R². Metrik utama ditulis di
  `PROTOKOL.md`. Hasil konfigurasi akhir dilaporkan sebagai rerata ± simpangan baku dari 3 seed.
- Anggaran komputasi ≤ 20 menit pelatihan per run di CPU laptop (atau sesuai yang disetujui
  pembimbing untuk kasus tim); catat `--durasi` dan `--perangkat`.
- `data_hash` dihitung dari berkas di `data/MANIFEST.json` dan split; jangan diisi manual.

## Jalur model

| Jalur | Keluarga | Modul |
|---|---|---|
| `cnn` | CNN (1D/2D sesuai data) | 05 |
| `tl` | Transfer learning / fine-tuning model pralatih | 06 |
| `rnn` | RNN → LSTM/GRU | 07–08 |
| `trf` | Transformer encoder | 09 |
| `ae` | Autoencoder → representasi untuk klasifikasi/regresi/anomali | — |

Pembimbing boleh menyesuaikan pilihan jalur dengan sifat data kasus tim. Syarat semua model:
optimizer dengan alasan tertulis, ≥ 1 regularisasi, tuning hyperparameter dengan catatan
pencarian, ≥ 2 ablation, 3 seed pada konfigurasi akhir.

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.

## Purwarupa inferensi yang diajukan — Kartu 26

### Pemilihan model

Purwarupa yang diajukan menggunakan MFCC–Random Forest konfigurasi P0. P0 unggul
atas P1 pada tiap seed dan tersedia sebagai artefak Joblib berukuran 375,69 KiB
yang dapat langsung menerima WAV satu detik. Tabel di atas menunjukkan galat
tiap jalur DL lebih rendah pada validasi yang sama.

| Konfigurasi | Rata-rata MAE (PWM) | Rata-rata RMSE (PWM) | Rata-rata R² |
|---|---:|---:|---:|
| P0 | 11,50 | 28,83 | 0,8776 |
| P1 | 31,68 | 44,76 | 0,7050 |

P0 menghasilkan MAE sekitar 63,7% lebih rendah daripada P1. Model akhir
dilatih menggunakan seed 1 dan disimpan sebagai
`models/123450102/mfcc_rf_p0_seed1.joblib`.

### Ukuran artefak dan latensi

| Komponen | Hasil |
|---|---:|
| Format artefak | Joblib |
| Ukuran model | 375,69 KiB |
| Perangkat pengukuran | CPU laptop |
| Durasi audio masukan | 1 detik |
| Rata-rata latensi prediksi (5 contoh) | 112,386 ms |

Pengukuran awal mencakup prediksi model setelah fitur MFCC siap. Di JARVIS, lima
WAV di bawah menghasilkan median 26,63 ms untuk prediksi dan 27,55 ms untuk baca
WAV, ekstraksi MFCC, dan prediksi. Model dimuat sebelum pengukuran, memakai
pengaturan tersimpan `n_jobs=-1` dan 10 pemanasan.

### Contoh inferensi data validasi

Lima contoh berikut berasal dari ulangan validasi 7.

| No. | PWM aktual | PWM prediksi | Galat absolut |
|---:|---:|---:|---:|
| 1 | 255 | 255,00 | 0,00 |
| 2 | 0 | 0,00 | 0,00 |
| 3 | 96 | 128,00 | 32,00 |
| 4 | 160 | 158,36 | 1,64 |
| 5 | 224 | 196,20 | 27,80 |

MAE kelima contoh tersebut adalah 12,288 PWM. Nilai ini merupakan ringkasan
lima contoh, bukan MAE seluruh data validasi.

Dari akar repo, coba inferensi dengan salah satu contoh WAV yang tersedia.
Artefak Joblib diekspor dengan scikit-learn 1.9.1; gunakan versi tersebut untuk inferensi tanpa
peringatan versi (saat dimuat dengan scikit-learn 1.9.0, muncul `InconsistentVersionWarning`
dengan hasil prediksi lima contoh yang sama).

```bash
python -m models.123450102.inferensi results/baseline/contoh_validasi_u7.wav
```

### Batasan interpretasi

Model memperkirakan duty PWM kipas berdasarkan karakteristik audio, bukan
mengukur kecepatan putaran kipas secara langsung. Prediksi dibatasi pada
rentang 0–255 PWM. Contoh inferensi ini menggunakan data validasi dan tidak
menggunakan ulangan pengujian 13–15.
